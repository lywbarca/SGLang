# SPDX-License-Identifier: Apache-2.0
"""Per-layer bs=1 decode CUDA graphs & native C++ async pipeline for AnyBCQ MPMoE.

Eliminates SGLang eager per-layer Python overhead on single-token decode while
keeping SGLang's paged KV cache and FlashInfer attention backend intact:
  - Layer 0: `_l0_prefix_graph` (input_layernorm + early L0 prefetch packet)
             followed by `_qkv_graphs[0]` (qkv_proj + qk_norm + rope +
             optional fused KV store & FlashInfer paged decode attention).
  - Layer L>0: fused `_qkv_graphs[L]` (residual add + input_layernorm +
               qkv_proj + qk_norm + rope + optional fused KV store & FlashInfer
               paged decode attention).
  - Suffix: fused `_suffix_graphs[L]` (o_proj + residual add + post_attn_layernorm +
            router + softmax/topk + precision_predictor + query/route packet +
            parallel next-layer forecast on `_pred_stream`).
  - MoE execution: native C++ async pipeline (`_cache.create_async_routes` /
    `async_begin` / `async_enqueue(..., replay_suffix=True)` / `async_finish`)
    for `mpmoe_off` & `mpmoe_on`, or synchronous graphed `compute_decider_native`
    / `compute_native` fallback.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.layers.radix_attention import get_attn_backend
from sglang.srt.models.utils import apply_qk_norm

logger = logging.getLogger(__name__)


def _capture_graph(fn, stream: torch.cuda.Stream):
    stream.wait_stream(torch.cuda.current_stream(stream.device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = fn()
    stream.synchronize()
    return graph, out


class AnyBCQDecodeGraphRunner:
    """Captures and replays per-layer bs=1 decode graphs for Qwen3-MoE."""

    def __init__(self, runtime: Any, model: Any, forward_batch: Any) -> None:
        self.rt = runtime
        self.model = model
        self.device = runtime.device
        self.dtype = runtime.activation_dtype
        self.num_layers = runtime.num_layers
        self.num_experts = runtime.num_experts
        self.top_k = runtime.top_k
        self.hidden_size = runtime.hidden_size
        self.norm_topk_prob = runtime.norm_topk_prob
        self.enable_predictors = runtime.enable_predictors
        self.enable_decider = runtime.enable_decider
        self.use_async = (
            self.enable_predictors
            and os.environ.get("SGLANG_ANYBCQ_DISABLE_ASYNC_DECODE", "0") != "1"
        )

        self._async_workspace: Any = None
        self._async_ready: Optional[torch.Tensor] = None
        self._async_compute_stream: Optional[torch.cuda.Stream] = None
        self._l0_pred_owner: Any = None
        self._future_owners: List[Any] = []
        self._native_deciders: List[Any] = []
        self._owners: List[Any] = []
        self._closed = False

        self._attn_backend: Any = None
        self._graph_attn: bool = False
        self._cg_decode_wrapper: Any = None
        self._g_out_cache_loc: Optional[torch.Tensor] = None

        self._capture_all(forward_batch)

    @torch.inference_mode()
    def _capture_all(self, forward_batch: Any) -> None:
        t0 = time.perf_counter()
        from mpmoe import _cache
        from mpmoe.runtime.kernels import kernels
        from mpmoe.runtime.packet import PredictionPacketOwner

        rt = self.rt
        cache = rt.cache
        stream = cache._capture_stream
        kernel_mod = kernels()

        layers = self.model.layers
        layer0 = layers[0]
        attn0 = layer0.self_attn
        attn_out_dim = attn0.num_heads * attn0.head_dim

        # Check if we can fuse FlashInfer paged decode attention directly into _qkv_graphs
        attn_backend = get_attn_backend()
        self._attn_backend = attn_backend
        try:
            from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend

            can_graph_attn = (
                os.environ.get("SGLANG_ANYBCQ_DISABLE_GRAPH_ATTN", "0") != "1"
                and isinstance(attn_backend, FlashInferAttnBackend)
                and not getattr(attn_backend, "decode_uses_dequant_workspace", False)
                and not getattr(attn_backend, "use_sliding_window_kv_pool", False)
                and getattr(attn_backend, "num_wrappers", 1) == 1
                and forward_batch is not None
                and forward_batch.out_cache_loc is not None
            )
        except Exception:
            can_graph_attn = False

        if can_graph_attn:
            if not getattr(attn_backend, "decode_cuda_graph_metadata", None):
                attn_backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
            attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
            self._cg_decode_wrapper = attn_backend.decode_cuda_graph_metadata[1][0]
            self._g_out_cache_loc = forward_batch.out_cache_loc.clone()
            self._graph_attn = True

        # Static shared decode tensors
        self._g_pos = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_hidden = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
        self._g_residual = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
        self._g_attn_out = torch.zeros((1, attn_out_dim), dtype=self.dtype, device=self.device)
        self._expert_input = kernel_mod.decode_input(cache._scheduled_executor)
        self._moe_out = cache._scheduled_output.view(1, self.hidden_size)
        self._pred_stream = (
            torch.cuda.Stream(device=self.device) if self.enable_predictors else None
        )

        # Ensure decode projections are fused for all precision predictors
        if self.enable_predictors:
            for policy in rt.precision_predictors:
                policy.prepare_decode_projection(fuse_gate=True)

        self._l0_prefix_graph: Optional[torch.cuda.CUDAGraph] = None
        self._l0_normed: Optional[torch.Tensor] = None
        self._l0_pred_pkt: Optional[torch.Tensor] = None
        self._qkv_graphs: List[torch.cuda.CUDAGraph] = []
        self._qkv_outs: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        self._suffix_graphs: List[torch.cuda.CUDAGraph] = []
        self._routes: List[Tuple[Any, ...]] = []
        self._joint_packets: List[Optional[torch.Tensor]] = []
        self._route_pkts: List[Optional[torch.Tensor]] = []
        self._future_pkts: List[Optional[torch.Tensor]] = []
        self._post_norm_bufs: List[torch.Tensor] = []
        self._final_graphs: List[Optional[torch.cuda.CUDAGraph]] = []
        self._replace_graphs: List[Optional[torch.cuda.CUDAGraph]] = []
        self._replace_weights_bufs: List[Optional[torch.Tensor]] = []
        self._choice_devices: List[Optional[torch.Tensor]] = []
        self._weights_graphs: List[Optional[torch.cuda.CUDAGraph]] = []
        self._weights_outs: List[Optional[torch.Tensor]] = []

        def _project_qkv(lid: int, attn_mod, normed_in):
            qkv, _ = attn_mod.qkv_proj(normed_in)
            q, k, v = qkv.split([attn_mod.q_size, attn_mod.kv_size, attn_mod.kv_size], dim=-1)
            q, k = apply_qk_norm(
                q=q,
                k=k,
                q_norm=attn_mod.q_norm,
                k_norm=attn_mod.k_norm,
                head_dim=attn_mod.head_dim,
                alt_stream=None,
            )
            q, k = attn_mod.rotary_emb(self._g_pos, q, k)
            if self._graph_attn:
                rad = attn_mod.attn
                k_3d = k.view(-1, rad.tp_k_head_num, rad.qk_head_dim)
                v_3d = v.view(-1, rad.tp_v_head_num, rad.v_head_dim)
                attn_backend.token_to_kv_pool.set_kv_buffer(
                    rad,
                    self._g_out_cache_loc,
                    k_3d,
                    v_3d,
                    *attn_backend._kv_write_scales(rad),
                )
                kv_cache = attn_backend.kv_layers.read(lid).kv()
                o = self._cg_decode_wrapper.forward(
                    q.contiguous().view(-1, rad.tp_q_head_num, rad.head_dim),
                    kv_cache,
                    sm_scale=rad.scaling,
                    logits_soft_cap=rad.logit_cap,
                    k_scale=rad.k_scale_float,
                    v_scale=rad.v_scale_float,
                )
                self._g_attn_out.copy_(o.view(1, -1))
                return None
            return q, k, v

        with torch.cuda.device(self.device):
            for lid in range(self.num_layers):
                layer = layers[lid]
                attn_mod = layer.self_attn
                gate_weight = layer.mlp.gate.weight

                # --- 1. Prefix + QKV/QKNorm/RoPE (+ optional FlashInfer paged decode) graph ---
                if lid == 0:
                    def _l0_prefix_fn(_l=layer):
                        self._g_residual.copy_(self._g_hidden)
                        normed = _l.input_layernorm(self._g_hidden)
                        if self.enable_predictors:
                            pkt = rt.precision_predictors[0].predict_pre(
                                normed, self.top_k, packet=True
                            )
                        else:
                            pkt = None
                        return normed, pkt

                    self._l0_prefix_graph, (self._l0_normed, self._l0_pred_pkt) = _capture_graph(
                        _l0_prefix_fn, stream
                    )
                    if self._l0_pred_pkt is not None:
                        self._l0_pred_owner = PredictionPacketOwner(self._l0_pred_pkt)
                    with torch.cuda.stream(stream):
                        self._l0_prefix_graph.replay()
                    stream.synchronize()

                    qkv_g, qkv_out = _capture_graph(
                        lambda _lid=lid, _a=attn_mod: _project_qkv(_lid, _a, self._l0_normed),
                        stream,
                    )
                    self._qkv_graphs.append(qkv_g)
                    self._qkv_outs.append(qkv_out)
                else:
                    def _prefix_qkv_fn(_lid=lid, _l=layer, _a=attn_mod):
                        self._g_residual.add_(self._moe_out)
                        normed = _l.input_layernorm(self._g_residual)
                        return _project_qkv(_lid, _a, normed)

                    qkv_g, qkv_out = _capture_graph(_prefix_qkv_fn, stream)
                    self._qkv_graphs.append(qkv_g)
                    self._qkv_outs.append(qkv_out)

                # --- 2. Suffix + Router + TopK + Predictor/Decider packet graph ---
                post_buf = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)
                self._post_norm_bufs.append(post_buf)

                has_next = lid + 1 < self.num_layers
                joint_pkt = None
                route_pkt_out = None
                future_pkt_out = None
                if self.enable_predictors:
                    k = self.top_k
                    e = self.num_experts
                    actual_len = (3 * k + e + k * 64) if self.enable_decider else (4 * k)
                    future_len = (e + 4 * k) if has_next else 0
                    joint_pkt = torch.empty(
                        actual_len + future_len, device=self.device, dtype=torch.int32
                    )
                    actual_view = joint_pkt[:actual_len]
                    route_pkt_out = (
                        actual_view.view(torch.float32)
                        if self.enable_decider
                        else actual_view.view(k, 4)
                    )
                    future_pkt_out = joint_pkt[actual_len:] if future_len else None

                self._joint_packets.append(joint_pkt)
                self._route_pkts.append(route_pkt_out)
                self._future_pkts.append(future_pkt_out)

                def _suffix_fn(
                    _l=layer,
                    _a=attn_mod,
                    _gw=gate_weight,
                    _pb=post_buf,
                    _lid=lid,
                    _has_next=has_next,
                    _rpkt=route_pkt_out,
                    _fpkt=future_pkt_out,
                ):
                    o_out, _ = _a.o_proj(self._g_attn_out)
                    self._g_residual.add_(o_out)
                    post_norm = _l.post_attention_layernorm(self._g_residual)
                    _pb.copy_(post_norm)
                    self._expert_input.copy_(post_norm)

                    cur_s = torch.cuda.current_stream(self.device)
                    future_res = None
                    if self.enable_predictors and _has_next:
                        self._pred_stream.wait_stream(cur_s)
                        with torch.cuda.stream(self._pred_stream):
                            future_res = rt.precision_predictors[_lid + 1].predict_pre(
                                _pb, self.top_k, packet=True, output=_fpkt
                            )

                    logits = F.linear(_pb, _gw)
                    logits_fp32 = logits.float()
                    probs = F.softmax(logits_fp32, dim=-1)
                    weights, selected = torch.topk(probs, self.top_k, dim=-1)
                    if self.norm_topk_prob:
                        weights = weights / weights.sum(dim=-1, keepdim=True)
                    weights = weights.to(logits.dtype)

                    if self.enable_predictors:
                        policy = rt.precision_predictors[_lid]
                        decider = rt.deciders[_lid] if self.enable_decider else None
                        bits, records = policy.predict_actual(
                            _pb,
                            logits_fp32,
                            selected,
                            weights,
                            _rpkt,
                            decider=decider,
                        )
                        if self.enable_decider and records is None:
                            records = decider.make_query_packet(
                                policy,
                                policy._actual_logits,
                                weights[0],
                                selected,
                                bits,
                                policy._actual_projection,
                                policy._actual_weights,
                                output=_rpkt,
                            )
                    else:
                        bits = rt._demand_bits_1
                        records = None

                    if self.enable_predictors and _has_next:
                        cur_s.wait_stream(self._pred_stream)
                    return (logits, probs, weights, selected, bits, records, future_res)

                suffix_g, route = _capture_graph(_suffix_fn, stream)
                self._suffix_graphs.append(suffix_g)
                self._routes.append(route)

                with torch.cuda.stream(stream):
                    suffix_g.replay()
                stream.synchronize()

                if self.enable_predictors and has_next and route[6] is not None:
                    self._future_owners.append(PredictionPacketOwner(route[6]))
                else:
                    self._future_owners.append(None)

                # --- 3. Reduce graph + NativeDecider (if enabled) ---
                if self.enable_predictors:
                    final_g, _ = _capture_graph(
                        lambda _w=route[2]: kernel_mod.apply_decode_reduce(
                            cache._scheduled_executor, _w
                        ),
                        stream,
                    )
                else:
                    final_g = None
                self._final_graphs.append(final_g)

                if self.enable_decider:
                    policy = rt.precision_predictors[lid]
                    decider = rt.deciders[lid]
                    probs_ref = route[1]
                    weights_ref = route[2]
                    selected_ref = route[3]
                    records_ref = route[5]

                    choice_dev = torch.zeros_like(selected_ref)
                    self._choice_devices.append(choice_dev)

                    def _rep_weights_fn(_p=probs_ref, _cd=choice_dev, _dt=weights_ref.dtype):
                        w = _p.detach().gather(1, _cd)
                        if self.norm_topk_prob:
                            w = w / w.sum(-1, keepdim=True)
                        return w.to(_dt)[0]

                    w_g, w_out = _capture_graph(_rep_weights_fn, stream)
                    self._weights_graphs.append(w_g)
                    self._weights_outs.append(w_out)

                    def _rep_reduce_fn(_fn=_rep_weights_fn):
                        w = _fn()
                        kernel_mod.apply_decode_reduce(cache._scheduled_executor, w)
                        return w

                    rep_g, rep_w = _capture_graph(_rep_reduce_fn, stream)
                    self._replace_graphs.append(rep_g)
                    self._replace_weights_bufs.append(rep_w)

                    with torch.autocast(device_type=self.device.type, enabled=False):
                        packet_keys = decider.key(policy.precision_head.pair_embedding)
                    packet_keys_cpu = packet_keys.detach().float().cpu().contiguous().numpy()

                    positions = cache._layers[lid]
                    owner_nd = (
                        post_buf,
                        route,
                        tuple(policy.parameters()),
                        tuple(decider.parameters()),
                        suffix_g,
                        records_ref,
                        packet_keys,
                        choice_dev,
                        w_g,
                        w_out,
                    )
                    nd_ws = _cache.create_native_decider(
                        cache._native,
                        lid,
                        positions[0],
                        len(positions),
                        selected_ref.numel(),
                        suffix_g.raw_cuda_graph_exec(),
                        records_ref.data_ptr(),
                        records_ref.numel(),
                        choice_dev.data_ptr(),
                        w_g.raw_cuda_graph_exec(),
                        w_out.data_ptr(),
                        self._expert_input.data_ptr(),
                        0,
                        owner_nd,
                        packet_keys_cpu,
                        weights_ref.data_ptr(),
                    )
                    self._native_deciders.append(nd_ws)
                else:
                    self._choice_devices.append(None)
                    self._weights_graphs.append(None)
                    self._weights_outs.append(None)
                    self._replace_graphs.append(None)
                    self._replace_weights_bufs.append(None)
                    self._native_deciders.append(None)

            # Final model.norm graph
            def _final_norm_fn():
                self._g_residual.add_(self._moe_out)
                return self.model.norm(self._g_residual)

            self._final_norm_graph, self._final_norm_out = _capture_graph(_final_norm_fn, stream)

            # --- 4. Native C++ Async Decode Pipeline (for mpmoe_off & mpmoe_on) ---
            if self.use_async:
                self._setup_async_pipeline(kernel_mod, _cache, stream)

            torch.cuda.synchronize(self.device)

        logger.info(
            "Captured AnyBCQDecodeGraphRunner (%d layers, graph_attn=%s, async=%s, decider=%s) in %.2fs",
            self.num_layers,
            self._graph_attn,
            self._async_workspace is not None,
            self.enable_decider,
            time.perf_counter() - t0,
        )

    @torch.inference_mode()
    def _setup_async_pipeline(self, kernel_mod, _cache, stream: torch.cuda.Stream) -> None:
        cache = self.rt.cache
        predictor = self.rt.predictor

        descriptor = kernel_mod.decode_descriptors(cache._scheduled_executor)
        saved = descriptor.clone()
        if cache.thor_arena is not None:
            q_warm, coeff_warm = cache.thor_arena.warmup
        else:
            q_warm = torch.zeros((4, cache.layout.plane_bytes), device=self.device, dtype=torch.uint8)
            coeff_warm = torch.zeros(cache.layout.coefficient_bytes(4), device=self.device, dtype=torch.uint8)
        values = [
            [q_warm[p].data_ptr() for p in range(4)] + [coeff_warm.data_ptr(), 4, rank, -1]
            for rank in range(8)
        ]
        descriptor.copy_(torch.tensor(values, device=self.device, dtype=torch.int64))

        combined = []
        try:
            for lid in range(self.num_layers):
                route = self._routes[lid]
                weights_ref = route[2]
                probs_ref = route[1]

                full_g, _ = _capture_graph(
                    lambda _w=weights_ref: kernel_mod.apply_full_decode(
                        cache._scheduled_executor, _w
                    ),
                    stream,
                )
                full_rep_g = None
                rep_bufs = ()
                if self.enable_decider:
                    target = self._replace_weights_bufs[lid]
                    choice_dev = self._choice_devices[lid]
                    sel_buf = probs_ref.new_empty((1, self.top_k))
                    denom_buf = probs_ref.new_empty((1, 1))
                    rep_bufs = (sel_buf, denom_buf)

                    def _rep_w_inplace(_p=probs_ref, _cd=choice_dev, _s=sel_buf, _d=denom_buf, _t=target):
                        torch.gather(_p.detach(), 1, _cd, out=_s)
                        if self.norm_topk_prob:
                            torch.sum(_s, dim=-1, keepdim=True, out=_d)
                            torch.div(_s, _d, out=_s)
                        _t.copy_(_s[0])

                    def _full_rep_fn(_rw=_rep_w_inplace, _t=target):
                        _rw()
                        return kernel_mod.apply_full_decode(cache._scheduled_executor, _t)

                    full_rep_g, _ = _capture_graph(_full_rep_fn, stream)

                tails = []
                rep_tails = []
                for slot in range(9):
                    count, bit = (1, slot + 2) if slot < 3 else (slot - 1, 2)
                    tg, _ = _capture_graph(
                        lambda _w=weights_ref, _c=count, _b=bit: kernel_mod.apply_tail_decode(
                            cache._scheduled_executor, _w, _c, _b
                        ),
                        stream,
                    )
                    tails.append(tg)
                    rtg = None
                    if self.enable_decider:
                        def _tail_rep_fn(_rw=_rep_w_inplace, _t=target, _c=count, _b=bit):
                            _rw()
                            return kernel_mod.apply_tail_decode(
                                cache._scheduled_executor, _t, _c, _b
                            )

                        rtg, _ = _capture_graph(_tail_rep_fn, stream)
                    rep_tails.append(rtg)

                combined.append((full_g, full_rep_g, tails, rep_tails, rep_bufs))
        finally:
            stream.synchronize()
            descriptor.copy_(saved)

        control = kernel_mod.create_async_control()
        ready = torch.zeros(1, device=self.device, dtype=torch.int32)
        compute_stream = torch.cuda.Stream(device=self.device)
        self._async_compute_stream = compute_stream
        self._async_ready = ready

        entries = []
        owners = []
        pred_copy_stream = predictor.streams[self.device].cuda_stream
        for lid in range(self.num_layers):
            full_g, full_rep_g, tails, rep_tails, rep_bufs = combined[lid]
            route = self._routes[lid]
            positions = cache._layers[lid]
            nd_ws = self._native_deciders[lid]
            weights_ref = route[2]
            records_ref = route[5]
            future_ref = route[6]
            future_owner = self._future_owners[lid]
            final_g = self._final_graphs[lid]
            rep_g = self._replace_graphs[lid]
            suffix_g = self._suffix_graphs[lid]

            entries.append(
                (
                    lid,
                    positions[0],
                    len(positions),
                    self._expert_input.data_ptr(),
                    records_ref.data_ptr() if records_ref is not None else 0,
                    weights_ref.data_ptr(),
                    0,
                    nd_ws,
                    future_ref.data_ptr() if future_ref is not None else 0,
                    future_ref.numel() if future_ref is not None else 0,
                    pred_copy_stream if future_ref is not None else 0,
                    final_g.raw_cuda_graph_exec() if final_g is not None else 0,
                    rep_g.raw_cuda_graph_exec() if rep_g is not None else 0,
                    True,
                    full_g.raw_cuda_graph_exec(),
                    full_rep_g.raw_cuda_graph_exec() if full_rep_g is not None else 0,
                    tuple(g.raw_cuda_graph_exec() for g in tails),
                    tuple(g.raw_cuda_graph_exec() if g is not None else 0 for g in rep_tails),
                    suffix_g.raw_cuda_graph_exec(),
                )
            )
            owners.append(
                (
                    self._post_norm_bufs[lid],
                    route,
                    weights_ref,
                    future_ref,
                    future_owner,
                    self._expert_input,
                    final_g,
                    rep_g,
                    self._replace_weights_bufs[lid],
                    full_g,
                    full_rep_g,
                    tails,
                    rep_tails,
                    rep_bufs,
                    suffix_g,
                    self._joint_packets[lid],
                )
            )

        self._async_workspace = _cache.create_async_routes(
            cache._native,
            predictor._native,
            control,
            ready.data_ptr(),
            compute_stream.cuda_stream,
            entries,
            (kernel_mod, ready, compute_stream, cache._scheduled_executor, tuple(owners)),
            int(cache.provider.timeout * 1000),
        )

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ) -> torch.Tensor:
        rt = self.rt
        cache = rt.cache
        predictor = rt.predictor
        _cache = rt._cache_mod
        iteration = rt.iteration
        layers = self.model.layers
        prof = bool(rt._profile_out)
        rec_prof = prof and not (rt._skip_warmup_prof and rt._prefill_steps <= 1)

        cur_stream = torch.cuda.current_stream(self.device).cuda_stream
        self._g_pos.copy_(positions.view(1))
        self._g_hidden.copy_(self.model.embed_tokens(input_ids).view(1, self.hidden_size))

        if self._graph_attn:
            self._g_out_cache_loc.copy_(forward_batch.out_cache_loc)
            self._attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=False)

        async_ws = self._async_workspace
        async_active = async_ws is not None
        if async_active:
            _cache.async_begin(async_ws, iteration, cur_stream)

        try:
            for lid in range(self.num_layers):
                t0 = time.perf_counter_ns() if rec_prof else 0
                if lid == 0:
                    if self._l0_pred_owner is not None:
                        predictor.before_replay(0, self._l0_pred_owner)
                    self._l0_prefix_graph.replay()
                    if self._l0_pred_pkt is not None:
                        predictor.advance(iteration, 0)
                        predictor.publish(iteration, 0, self._l0_pred_pkt, self._l0_pred_owner)
                    elif not self.enable_predictors:
                        predictor.advance(iteration, 0)
                    self._qkv_graphs[0].replay()
                else:
                    self._qkv_graphs[lid].replay()
                    if async_active:
                        predictor.wake()
                    elif not self.enable_predictors:
                        predictor.advance(iteration, lid)

                t1 = time.perf_counter_ns() if rec_prof else 0
                if not self._graph_attn:
                    q, k, v = self._qkv_outs[lid]
                    attn_out = layers[lid].self_attn.attn(
                        q, k, v, forward_batch, save_kv_cache=True
                    )
                    self._g_attn_out.copy_(attn_out.view(1, -1))
                t2 = time.perf_counter_ns() if rec_prof else 0

                has_next = lid + 1 < self.num_layers
                if async_active:
                    if has_next and self._future_owners[lid] is not None:
                        predictor.before_replay(lid + 1, self._future_owners[lid])
                    _cache.async_enqueue(async_ws, lid, iteration, cur_stream, True)
                    t3 = time.perf_counter_ns() if rec_prof else 0
                else:
                    if self.enable_predictors and has_next and self._future_owners[lid] is not None:
                        predictor.before_replay(lid + 1, self._future_owners[lid])
                    self._suffix_graphs[lid].replay()
                    route = self._routes[lid]
                    if not self.enable_predictors:
                        cache.compute_native(
                            lid,
                            self._expert_input,
                            route[2][0],
                            route[3][0],
                            rt._demand_bits_1[0],
                            predictor,
                            iteration,
                            None,
                            None,
                        )
                    elif not self.enable_decider:
                        if has_next and route[6] is not None:
                            predictor.stage_future(
                                iteration, lid + 1, route[6], self._future_owners[lid]
                            )
                        cache.compute_native(
                            lid,
                            self._expert_input,
                            route[2][0],
                            route[3][0],
                            route[4][0],
                            predictor,
                            iteration,
                            None,
                            None,
                            route_records=route[5],
                        )
                    else:
                        cache.compute_decider_native(
                            self._native_deciders[lid],
                            predictor,
                            iteration,
                            None,
                        )
                        if has_next and route[6] is not None:
                            predictor.advance(iteration, lid + 1)
                            predictor.publish(
                                iteration, lid + 1, route[6], self._future_owners[lid]
                            )
                    t3 = time.perf_counter_ns() if rec_prof else 0

                if rec_prof:
                    rt._timing_ns["decode_layer_calls"] += 1
                    rt._timing_ns["decode_qkv_rope_ns"] += t1 - t0
                    rt._timing_ns["decode_attn_core_ns"] += t2 - t1
                    rt._timing_ns["decode_cache_ns"] += t3 - t2

            self._final_norm_graph.replay()
            if async_active:
                _cache.async_finish(async_ws)
                async_active = False
            return self._final_norm_out.clone()
        except BaseException:
            if async_active:
                try:
                    _cache.async_close(async_ws)
                    self._async_workspace = None
                except Exception:
                    pass
            try:
                predictor.cancel(iteration, self.num_layers - 1, None)
            except Exception:
                pass
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._async_workspace is not None:
            try:
                self.rt._cache_mod.async_close(self._async_workspace)
            except Exception:
                pass
            self._async_workspace = None
        if self._l0_pred_owner is not None:
            try:
                self._l0_pred_owner.close()
            except Exception:
                pass
            self._l0_pred_owner = None
        for owner in self._future_owners:
            if owner is not None:
                try:
                    owner.close()
                except Exception:
                    pass
        self._future_owners.clear()
        self._native_deciders.clear()
