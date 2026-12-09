# SPDX-License-Identifier: Apache-2.0
"""SGLang runtime bridge for PairMoE / mpmoe native `_cache`.

Supports three NVMe-backed cache modes (controlled via `SGLANG_ANYBCQ_CACHE_MODE`):
  - `demand`:    3 GiB UMA + io_uring O_DIRECT NVMe bit-plane cache, fixed 4-bit,
                 no prefetch predictor and no decider.
  - `mpmoe_off`: 3 GiB UMA + io_uring NVMe bit-plane cache + 48-layer GPU
                 Precision/Prefetch predictors (captured per-layer CUDA graphs) +
                 C++ background PredictionWorker async prefetch + 2/3/4-bit mixed
                 precision (`enable_decider=False`).
  - `mpmoe_on`:  Full PairMoE: everything in `mpmoe_off` + fused
                 `precision_query_packet` + C++ `NativeDecider`
                 (`create_native_decider` / `dispatch_native_decider`) with
                 captured replacement-weight CUDA graph and online
                 HIT/LOAD/LOWER/REPLACE.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_DEFAULT_EXT_DIR = "/home/nolan/lyw/sglang-anybcq-ext"
_DEFAULT_PACKED_WEIGHTS = "/home/nolan/moe/weights/mixed.bin"
_DEFAULT_PREDICTOR_PATH = "/mnt/user-ssd/tomorin/xc/models/qwen3-predictor-fp16.pt"
_DEFAULT_CACHE_BYTES = 3 * 1024**3  # 3 GiB Thor budget

VALID_CACHE_MODES = ("resident", "demand", "mpmoe_off", "mpmoe_on")

_GLOBAL_RUNTIME: Optional["AnyBCQMPMoERuntime"] = None


def get_anybcq_cache_mode() -> str:
    mode = os.environ.get("SGLANG_ANYBCQ_CACHE_MODE", "resident").strip().lower()
    if mode not in VALID_CACHE_MODES:
        raise ValueError(
            f"Invalid SGLANG_ANYBCQ_CACHE_MODE={mode!r}; expected one of {VALID_CACHE_MODES}"
        )
    return mode


def is_anybcq_cache_enabled() -> bool:
    return get_anybcq_cache_mode() != "resident"


def get_global_mpmoe_runtime() -> Optional["AnyBCQMPMoERuntime"]:
    return _GLOBAL_RUNTIME


def _ensure_mpmoe_env_defaults() -> None:
    defaults = {
        "THOR_WEIGHT_STORAGE": "uma",
        "THOR_IO_BACKEND": "uring",
        "THOR_IO_DEPTH": "2",
        "MPMOE_LOAD_FIRST": "1",
        "MPMOE_DECIDER_FAST": "1",
        "MPMOE_PREFETCH_INFLIGHT": "2",
        "MPMOE_JOINT_PLACEMENT": "1",
        "MPMOE_JOINT_PREFETCH_DEFER": "1",
        "MPMOE_PREFILL_SCAN_CACHE": "1",
        "MPMOE_PREFILL_LAYER_SCATTER": "1",
        "MPMOE_PREFILL_HALF_PREFETCH": "1",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def _import_mpmoe():
    ext_dir = os.environ.get("SGLANG_ANYBCQ_EXT_DIR", _DEFAULT_EXT_DIR)
    if ext_dir and Path(ext_dir).is_dir() and ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    import mpmoe  # noqa: F401
    return mpmoe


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


class AnyBCQMPMoERuntime:
    """Shared process-wide MPMoE native `_cache` + Predictor + NativeDecider runtime."""

    def __init__(
        self,
        *,
        mode: str,
        hf_config: Any,
        device: torch.device,
        group_size: int = 128,
        packed_weights_path: Optional[str] = None,
        predictor_path: Optional[str] = None,
        cache_bytes: Optional[int] = None,
        enable_runtime_stats: Optional[bool] = None,
    ) -> None:
        if mode not in ("demand", "mpmoe_off", "mpmoe_on"):
            raise ValueError(f"AnyBCQMPMoERuntime requires cache mode, got {mode!r}")

        _ensure_mpmoe_env_defaults()
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        _import_mpmoe()

        from mpmoe import _cache
        from mpmoe.runtime.anybcq import AnyBCQExpertLayout
        from mpmoe.runtime.checkpoint import load_deciders, load_predictors
        from mpmoe.runtime.expert_cache import ExpertCache
        from mpmoe.runtime.predictor import PrefetchPredictor
        from mpmoe.runtime.thor_staging import ThorStagingWeights

        self._cache_mod = _cache
        self.mode = mode
        self.enable_predictors = mode in ("mpmoe_off", "mpmoe_on")
        self.enable_decider = mode == "mpmoe_on"
        self.use_native_decider = (
            self.enable_decider
            and os.environ.get("SGLANG_ANYBCQ_DISABLE_NATIVE_DECIDER", "0") != "1"
        )
        self.use_decode_prep_graphs = (
            self.enable_predictors
            and os.environ.get("SGLANG_ANYBCQ_DISABLE_PREP_GRAPHS", "0") != "1"
        )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"AnyBCQMPMoERuntime requires CUDA device, got {self.device}")
        if self.device.index is None:
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")

        self.num_layers = int(hf_config.num_hidden_layers)
        self.num_experts = int(hf_config.num_experts)
        self.top_k = int(hf_config.num_experts_per_tok)
        self.hidden_size = int(hf_config.hidden_size)
        self.intermediate_size = int(hf_config.moe_intermediate_size)
        self.group_size = int(group_size)
        self.norm_topk_prob = bool(getattr(hf_config, "norm_topk_prob", True))
        self.activation_dtype = torch.float16

        self.packed_weights_path = (
            packed_weights_path
            or os.environ.get("SGLANG_ANYBCQ_PACKED_WEIGHTS", _DEFAULT_PACKED_WEIGHTS)
        )
        self.predictor_path = (
            predictor_path
            or os.environ.get("SGLANG_ANYBCQ_PREDICTOR_PATH", _DEFAULT_PREDICTOR_PATH)
        )
        self.cache_bytes = int(
            cache_bytes
            if cache_bytes is not None
            else os.environ.get("SGLANG_ANYBCQ_CACHE_BYTES", str(_DEFAULT_CACHE_BYTES))
        )
        if enable_runtime_stats is None:
            enable_runtime_stats = os.environ.get("SGLANG_ANYBCQ_ENABLE_STATS", "0") == "1"
        self.enable_runtime_stats = bool(enable_runtime_stats)

        self.iteration = -1
        self.is_prefill = False
        self._closed = False
        self._decider_stats: Counter = Counter()
        self._bit_histogram: Counter = Counter()
        self._decode_steps = 0
        self._prefill_steps = 0
        self._layer0_early_preds = 0
        self._future_prefetches = 0
        self._norm_hook_calls = 0
        self._metrics_out = os.environ.get("SGLANG_ANYBCQ_METRICS_OUT")
        self._profile_out = os.environ.get("SGLANG_ANYBCQ_PROFILE_OUT")
        self._skip_warmup_prof = os.environ.get("SGLANG_ANYBCQ_PROFILE_SKIP_WARMUP", "0") == "1" 
        self._timing_ns: Dict[str, int] = {
            "prefill_prep_ns": 0,
            "prefill_cache_ns": 0,
            "decode_norm_ns": 0,
            "decode_prep_ns": 0,
            "decode_cache_ns": 0,
            "decode_future_pub_ns": 0,
            "decode_layer_calls": 0,
            "prefill_layer_calls": 0,
            "decode_model_fwd_ns": 0,
            "prefill_model_fwd_ns": 0,
            "decode_attn_ns": 0,
            "prefill_attn_ns": 0,
            "decode_mlp_outer_ns": 0,
            "decode_lm_head_ns": 0,
            "decode_attn_prep_ns": 0,
            "decode_qkv_rope_ns": 0,
            "decode_attn_core_ns": 0,
            "decode_oproj_ns": 0,
            "decode_post_norm_ns": 0,
            "decode_mlp_gate_topk_ns": 0,
            "decode_mlp_experts_ns": 0,
            "decode_ffn_finish_ns": 0,
            "prefill_attn_prep_ns": 0,
            "prefill_qkv_rope_ns": 0,
            "prefill_attn_core_ns": 0,
            "prefill_oproj_ns": 0,
            "prefill_post_norm_ns": 0,
            "prefill_mlp_gate_topk_ns": 0,
            "prefill_mlp_experts_ns": 0,
            "prefill_ffn_finish_ns": 0,
        }

        # Persistent per-layer decode workspaces / CUDA graphs / NativeDecider capsules
        self._layer0_norm_buf: Optional[torch.Tensor] = None
        self._layer0_early_packet: Optional[torch.Tensor] = None
        self._layer0_early_owner: Any = None
        self._layer0_early_graph: Optional[torch.cuda.CUDAGraph] = None

        self._decode_hidden: List[torch.Tensor] = []
        self._decode_logits: List[torch.Tensor] = []
        self._decode_weights: List[torch.Tensor] = []
        self._decode_selected: List[torch.Tensor] = []
        self._decode_bits: List[torch.Tensor] = []
        self._route_packet_buf: List[torch.Tensor] = []
        self._future_packet_buf: List[Optional[torch.Tensor]] = []
        self._future_packet_owner: List[Any] = []
        self._decode_prep_graphs: List[Optional[torch.cuda.CUDAGraph]] = []
        self._nd_choice_device: List[Optional[torch.Tensor]] = []
        self._nd_weights_graphs: List[Optional[torch.cuda.CUDAGraph]] = []
        self._nd_replaced_weights: List[Optional[torch.Tensor]] = []
        self._native_deciders: List[Any] = []
        self._demand_bits_1: Optional[torch.Tensor] = None
        self._full_decode_runner: Any = None
        self._in_full_decode: bool = False
        self.use_full_decode_graphs: bool = (
            os.environ.get("SGLANG_ANYBCQ_DISABLE_FULL_DECODE_GRAPHS", "0") != "1"
        )

        # 1. Load GPU Precision/Prefetch predictors and Deciders if enabled
        self.precision_predictors: List[torch.nn.Module] = []
        self.deciders: List[torch.nn.Module] = []
        if self.enable_predictors:
            policies = load_predictors(self.predictor_path, hf_config)
            if self.enable_decider:
                deciders = load_deciders(self.predictor_path, policies)
            else:
                deciders = []
            self.precision_predictors = [
                p.to(dtype=self.activation_dtype, device=self.device).eval() for p in policies
            ]
            self.deciders = [
                d.to(dtype=self.activation_dtype, device=self.device).eval() for d in deciders
            ]
            for policy in self.precision_predictors:
                policy.prepare_decode_projection(fuse_gate=True)

        # 2. Initialize NVMe O_DIRECT provider + 3 GiB UMA ExpertCache
        self.layout = AnyBCQExpertLayout(
            self.hidden_size, self.intermediate_size, self.group_size
        )
        keys = [
            (layer_id, expert_id)
            for layer_id in range(self.num_layers)
            for expert_id in range(self.num_experts)
        ]
        self.host_provider = ThorStagingWeights(
            keys,
            self.layout,
            self.packed_weights_path,
            self.cache_bytes,
            60.0,
            32,
        )
        self.host_provider.start()

        self.cache = None
        self.predictor = None
        try:
            with torch.cuda.device(self.device):
                self.cache = ExpertCache(
                    self.host_provider,
                    keys,
                    self.device,
                    self.cache_bytes,
                    enable_runtime_stats=self.enable_runtime_stats,
                    eviction_policy="mpmoe",
                )
                self.cache.route_top_k = self.top_k
                self.cache.decode_group_limit = 8
                if self.enable_decider:
                    _cache.enable_decider(self.cache._native)
                _cache.lookahead_enabled(self.cache._native, self.enable_predictors)
                _cache.configure_native_routes(
                    self.cache._native, max(self.num_experts * 3, self.top_k * 2)
                )
                self.cache.warmup_graphs()
                self.predictor = PrefetchPredictor(
                    self.num_layers, self.num_experts, self.cache, self.top_k
                )
                self._demand_bits_1 = torch.full(
                    (1, self.top_k), 4, dtype=torch.int64, device=self.device
                )
                self._setup_decode_fast_paths()
        except BaseException:
            self.close()
            raise

        atexit.register(self.close)
        logger.info(
            "Initialized AnyBCQMPMoERuntime: mode=%s, cache_bytes=%d, packed=%s, "
            "predictors=%d, deciders=%d, native_decider=%s, prep_graphs=%s, device=%s",
            self.mode,
            self.cache_bytes,
            self.packed_weights_path,
            len(self.precision_predictors),
            len(self.deciders),
            self.use_native_decider,
            self.use_decode_prep_graphs,
            self.device,
        )

    @torch.inference_mode()
    def _setup_decode_fast_paths(self) -> None:
        """Allocate persistent decode buffers, capture per-layer predictor/decider
        CUDA graphs, and build C++ NativeDecider workspaces when enabled."""
        if not self.enable_predictors:
            self._decode_hidden = [
                torch.zeros((1, self.hidden_size), dtype=torch.float16, device=self.device)
            ]
            self._decode_weights = [
                torch.zeros((1, self.top_k), dtype=torch.float16, device=self.device)
            ]
            self._decode_selected = [
                torch.zeros((1, self.top_k), dtype=torch.int64, device=self.device)
            ]
            return

        from mpmoe.runtime.packet import PredictionPacketOwner

        stream = self.cache._capture_stream
        k = self.top_k
        e = self.num_experts
        h = self.hidden_size
        dev = self.device

        # Layer-0 early prediction buffer + captured CUDA graph
        self._layer0_norm_buf = torch.zeros((1, h), dtype=torch.float16, device=dev)
        self._layer0_early_packet = torch.empty(e + 4 * k, dtype=torch.int32, device=dev)
        self._layer0_early_owner = PredictionPacketOwner(self._layer0_early_packet)
        if self.use_decode_prep_graphs:
            p0 = self.precision_predictors[0]
            self._layer0_early_graph, _ = _capture_graph(
                lambda: p0.predict_pre(
                    self._layer0_norm_buf, k, packet=True, output=self._layer0_early_packet
                ),
                stream,
            )

        # Per-layer decode input/output buffers + captured fused prep graphs + NativeDeciders
        for layer_id in range(self.num_layers):
            policy = self.precision_predictors[layer_id]
            next_policy = (
                self.precision_predictors[layer_id + 1]
                if layer_id + 1 < self.num_layers
                else None
            )
            decider = self.deciders[layer_id] if self.enable_decider else None

            h_buf = torch.zeros((1, h), dtype=torch.float16, device=dev)
            logits_buf = torch.zeros((1, e), dtype=torch.float32, device=dev)
            w_buf = torch.full((1, k), 1.0 / k, dtype=torch.float16, device=dev)
            sel_buf = torch.arange(k, dtype=torch.int64, device=dev).unsqueeze(0)

            if self.enable_decider:
                pkt_buf = torch.empty(3 * k + e + k * 64, dtype=torch.float32, device=dev)
            else:
                pkt_buf = torch.empty((k, 4), dtype=torch.int32, device=dev)

            if next_policy is not None:
                fut_buf = torch.empty(e + 4 * k, dtype=torch.int32, device=dev)
                fut_owner = PredictionPacketOwner(fut_buf)
            else:
                fut_buf = None
                fut_owner = None

            self._decode_hidden.append(h_buf)
            self._decode_logits.append(logits_buf)
            self._decode_weights.append(w_buf)
            self._decode_selected.append(sel_buf)
            self._route_packet_buf.append(pkt_buf)
            self._future_packet_buf.append(fut_buf)
            self._future_packet_owner.append(fut_owner)

            if self.use_decode_prep_graphs:
                def _prep_step(
                    _policy=policy,
                    _next=next_policy,
                    _dec=decider,
                    _h=h_buf,
                    _lg=logits_buf,
                    _w=w_buf,
                    _sel=sel_buf,
                    _pkt=pkt_buf,
                    _fut=fut_buf,
                ):
                    bits_out, _ = _policy.predict_actual(
                        _h, _lg, _sel, route_weights=_w, route_output=_pkt, decider=_dec
                    )
                    if _next is not None:
                        _next.predict_pre(_h, k, packet=True, output=_fut)
                    return bits_out

                prep_graph, bits_out = _capture_graph(_prep_step, stream)
                self._decode_prep_graphs.append(prep_graph)
                self._decode_bits.append(bits_out)
            else:
                self._decode_prep_graphs.append(None)
                self._decode_bits.append(
                    torch.full((1, k), 4, dtype=torch.int64, device=dev)
                )

            if self.use_native_decider:
                assert decider is not None
                with torch.autocast(device_type=dev.type, enabled=False):
                    keys_gpu = decider.key(policy.precision_head.pair_embedding)
                keys_cpu = keys_gpu.detach().float().cpu().contiguous().numpy()
                decider._packet_keys = keys_gpu
                decider._packet_keys_cpu = keys_cpu

                choice_dev = torch.arange(k, dtype=torch.int64, device=dev).unsqueeze(0)

                def _replace_weights(_lg=logits_buf, _ch=choice_dev, _norm=self.norm_topk_prob):
                    probs = F.softmax(_lg, dim=-1)
                    gathered = probs.gather(1, _ch)
                    if _norm:
                        gathered = gathered / gathered.sum(dim=-1, keepdim=True)
                    return gathered.to(torch.float16)[0]

                weights_graph, replaced_w = _capture_graph(_replace_weights, stream)
                self._nd_choice_device.append(choice_dev)
                self._nd_weights_graphs.append(weights_graph)
                self._nd_replaced_weights.append(replaced_w)

                score_graph_exec = (
                    self._decode_prep_graphs[layer_id].raw_cuda_graph_exec()
                    if self._decode_prep_graphs[layer_id] is not None
                    else weights_graph.raw_cuda_graph_exec()
                )
                positions = self.cache._layers[layer_id]
                owner = (
                    h_buf,
                    logits_buf,
                    w_buf,
                    sel_buf,
                    pkt_buf,
                    keys_gpu,
                    choice_dev,
                    weights_graph,
                    replaced_w,
                    self._decode_prep_graphs[layer_id],
                    tuple(policy.parameters()),
                    tuple(decider.parameters()),
                )
                ws = self._cache_mod.create_native_decider(
                    self.cache._native,
                    layer_id,
                    positions[0],
                    len(positions),
                    k,
                    score_graph_exec,
                    pkt_buf.data_ptr(),
                    pkt_buf.numel(),
                    choice_dev.data_ptr(),
                    weights_graph.raw_cuda_graph_exec(),
                    replaced_w.data_ptr(),
                    h_buf.data_ptr(),
                    0,  # shared_graph
                    owner,
                    keys_cpu,
                    w_buf.data_ptr(),
                )
                self.cache._native_decoders[layer_id] = ws
                self._native_deciders.append(ws)
            else:
                self._nd_choice_device.append(None)
                self._nd_weights_graphs.append(None)
                self._nd_replaced_weights.append(None)
                self._native_deciders.append(None)

    @classmethod
    def get_or_create(
        cls,
        *,
        hf_config: Any,
        device: torch.device,
        group_size: int = 128,
    ) -> "AnyBCQMPMoERuntime":
        global _GLOBAL_RUNTIME
        if _GLOBAL_RUNTIME is not None and not _GLOBAL_RUNTIME._closed:
            return _GLOBAL_RUNTIME
        mode = get_anybcq_cache_mode()
        _GLOBAL_RUNTIME = cls(
            mode=mode,
            hf_config=hf_config,
            device=device,
            group_size=group_size,
        )
        return _GLOBAL_RUNTIME

    # ------------------------------------------------------------------
    # Forward-pass lifecycle hooks (called by Qwen3MoeForCausalLM)
    # ------------------------------------------------------------------
    def record_timing(self, key: str, delta_ns: int) -> None:
        self._timing_ns[key] = self._timing_ns.get(key, 0) + delta_ns

    def begin_forward(self, is_prefill: bool) -> None:
        if self._closed:
            raise RuntimeError("AnyBCQMPMoERuntime is closed")
        if is_prefill and self._prefill_steps > 0:
            # Drain leftover async prefetch / pinned sources from previous request
            # (matches moe-optimal finish_request() + drain() between requests).
            self.predictor.advance(-1, self.num_layers)
            self.predictor.drain()
            self.host_provider.discard_predictions()
            self.cache.synchronize()
            self.cache.reap_sources()
            self.host_provider.discard_predictions()
        self.iteration += 1
        self.is_prefill = bool(is_prefill)
        if self.is_prefill:
            self._prefill_steps += 1
        else:
            self._decode_steps += 1
        self.predictor.advance(self.iteration, -1)
        if self.is_prefill:
            self.cache.reset_probabilities(1.0 / self.num_experts)

    @torch.inference_mode()
    def forward_decode_bs1(
        self,
        model: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("AnyBCQMPMoERuntime is closed")
        self._in_full_decode = True
        try:
            if self._full_decode_runner is None:
                from sglang.srt.layers.quantization.anybcq_decode_graph import (
                    AnyBCQDecodeGraphRunner,
                )
                self._full_decode_runner = AnyBCQDecodeGraphRunner(self, model, forward_batch)
            return self._full_decode_runner.forward(input_ids, positions, forward_batch)
        finally:
            self._in_full_decode = False

    @torch.inference_mode()
    def on_input_layernorm(self, layer_id: int, normalized: torch.Tensor) -> None:
        if self._closed or self._in_full_decode or normalized.shape[0] == 0:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        if not self.enable_predictors:
            return
        t0 = time.perf_counter_ns() if self._profile_out else 0
        self._norm_hook_calls += 1
        if layer_id == 0:
            self._layer0_early_preds += 1
            if normalized.shape[0] == 1 and self._layer0_early_graph is not None:
                self.predictor.before_replay(0, self._layer0_early_owner)
                self._layer0_norm_buf.copy_(normalized)
                self._layer0_early_graph.replay()
                self.predictor.advance(self.iteration, 0)
                self.predictor.publish(
                    self.iteration, 0, self._layer0_early_packet, self._layer0_early_owner
                )
            else:
                self._prepare_prediction(0, normalized)
        elif self.is_prefill or normalized.shape[0] > 1:
            self.predictor.advance(self.iteration, layer_id)
        if self._profile_out and not self.is_prefill:
            self._timing_ns["decode_norm_ns"] += time.perf_counter_ns() - t0

    @torch.inference_mode()
    def _make_future_packet(self, target_layer: int, hidden: torch.Tensor):
        policy = self.precision_predictors[target_layer]
        flat = hidden.reshape(-1, self.hidden_size)
        if flat.shape[0] == 1:
            return policy.predict_pre(flat, self.top_k, packet=True)
        logits, ids, bits = policy.predict_pre(flat, self.top_k)
        probabilities = logits.float().softmax(-1)
        mask = torch.zeros_like(probabilities, dtype=torch.bool).scatter_(1, ids, True).any(0)
        precision = (
            torch.zeros_like(probabilities)
            .scatter_(1, ids, bits.to(probabilities.dtype))
            .amax(0)
        )
        return torch.stack((probabilities.amax(0), mask.to(probabilities.dtype), precision))

    @torch.inference_mode()
    def _prepare_prediction(self, target_layer: int, hidden: torch.Tensor) -> None:
        from mpmoe.runtime.packet import PredictionPacketOwner

        self.predictor.advance(self.iteration, target_layer)
        packet = self._make_future_packet(target_layer, hidden)
        owner = PredictionPacketOwner(packet) if packet.dtype == torch.int32 else None
        self.predictor.publish(self.iteration, target_layer, packet, owner)

    @torch.inference_mode()
    def _stage_future_prefetch(self, layer_id: int, hidden: torch.Tensor) -> None:
        target = layer_id + 1
        if target >= self.num_layers:
            return
        from mpmoe.runtime.packet import PredictionPacketOwner

        packet = self._make_future_packet(target, hidden)
        owner = PredictionPacketOwner(packet)
        self._future_prefetches += 1
        self.predictor.stage_future(self.iteration, target, packet, owner)

    @torch.inference_mode()
    def _decide_decode_fallback(
        self,
        layer_id: int,
        hidden: torch.Tensor,
        router_logits: torch.Tensor,
        weights_1d: torch.Tensor,
        selected_2d: torch.Tensor,
        bits_2d: torch.Tensor,
        states: Any,
        *,
        snapshot: Any,
        normalize: bool = True,
    ) -> Dict[str, Any]:
        policy = self.precision_predictors[layer_id]
        decider = self.deciders[layer_id]
        packet, _ = decider.packet(policy, hidden, router_logits, weights_1d, selected_2d, bits_2d)
        packed = packet.cpu().numpy()
        k = selected_2d.numel()
        chosen = self._cache_mod.decider_select(snapshot, packed, k, True)
        if "REPLACE" in chosen["actions"]:
            chosen["weights"], _ = decider.final_weights(
                router_logits, chosen["expert_ids"], weights_1d.dtype, normalize=normalize
            )
        else:
            chosen["weights"] = weights_1d
        self._decider_stats.update(
            calls=1,
            exact_hits=chosen["exact_hits"],
            ready_hits=chosen["ready_hits"],
            cache_hits=chosen["cache_hits"],
            cache_ready_hits=chosen["cache_ready_hits"],
        )
        if self.enable_runtime_stats:
            self._decider_stats.update(chosen["actions"])
            self._decider_stats.update(candidate_count=sum(chosen["candidate_counts"]))
        return chosen

    # ------------------------------------------------------------------
    # Per-layer MoE execution (called by AnyBCQFusedMoEMethod.apply)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def execute_layer(
        self,
        layer_id: int,
        hidden: torch.Tensor,
        router_logits: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        norm_topk_prob: Optional[bool] = None,
    ) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("AnyBCQMPMoERuntime is closed")
        if self.iteration < 0:
            self.begin_forward(is_prefill=hidden.shape[0] > 1)
        if norm_topk_prob is None:
            norm_topk_prob = self.norm_topk_prob

        num_tokens = hidden.shape[0]
        prof = bool(self._profile_out) and not (self._skip_warmup_prof and self._prefill_steps <= 1)

        try:
            # ==========================================================
            # FAST PATH: Single-token Decode (T == 1)
            # ==========================================================
            if num_tokens == 1:
                if prof:
                    self._timing_ns["decode_layer_calls"] += 1
                    t0 = time.perf_counter_ns()

                if not self.enable_predictors:
                    h_buf = self._decode_hidden[0]
                    w_buf = self._decode_weights[0]
                    sel_buf = self._decode_selected[0]
                    h_buf.copy_(hidden)
                    w_buf.copy_(topk_weights)
                    sel_buf.copy_(topk_ids)
                    self.predictor.advance(self.iteration, layer_id)
                    if self.enable_runtime_stats:
                        self._bit_histogram["bit_4"] += self.top_k
                    if prof:
                        t1 = time.perf_counter_ns()
                        self._timing_ns["decode_prep_ns"] += t1 - t0
                    out, _ = self.cache.compute_native(
                        layer_id,
                        h_buf,
                        w_buf[0],
                        sel_buf[0],
                        self._demand_bits_1[0],
                        self.predictor,
                        self.iteration,
                        None,
                        None,
                    )
                    if prof:
                        self._timing_ns["decode_cache_ns"] += time.perf_counter_ns() - t1

                elif self.use_decode_prep_graphs:
                    has_next = layer_id + 1 < self.num_layers
                    if has_next:
                        self.predictor.before_replay(
                            layer_id + 1, self._future_packet_owner[layer_id]
                        )

                    h_buf = self._decode_hidden[layer_id]
                    logits_buf = self._decode_logits[layer_id]
                    w_buf = self._decode_weights[layer_id]
                    sel_buf = self._decode_selected[layer_id]
                    h_buf.copy_(hidden)
                    logits_buf.copy_(router_logits)
                    w_buf.copy_(topk_weights)
                    sel_buf.copy_(topk_ids)

                    # Single CUDA graph replay computes BOTH:
                    #   - precision_route_packet (mpmoe_off) or precision_query_packet (mpmoe_on)
                    #   - next-layer future forecast packet (layer_id + 1)
                    self._decode_prep_graphs[layer_id].replay()

                    if self.enable_runtime_stats:
                        bits_ref = self._decode_bits[layer_id]
                        for b_val in (2, 3, 4):
                            cnt = int((bits_ref == b_val).sum().item())
                            if cnt:
                                self._bit_histogram[f"bit_{b_val}"] += cnt

                    if prof:
                        t1 = time.perf_counter_ns()
                        self._timing_ns["decode_prep_ns"] += t1 - t0

                    if not self.enable_decider:
                        if has_next:
                            self._future_prefetches += 1
                            self.predictor.stage_future(
                                self.iteration,
                                layer_id + 1,
                                self._future_packet_buf[layer_id],
                                self._future_packet_owner[layer_id],
                            )
                        out, _ = self.cache.compute_native(
                            layer_id,
                            h_buf,
                            w_buf[0],
                            sel_buf[0],
                            self._decode_bits[layer_id][0],
                            self.predictor,
                            self.iteration,
                            None,
                            None,
                            route_records=self._route_packet_buf[layer_id],
                        )
                        if prof:
                            self._timing_ns["decode_cache_ns"] += time.perf_counter_ns() - t1
                    elif self.use_native_decider:
                        # Single C++ ReleaseGIL call: snapshot + compact 664-float D2H +
                        # all-hit fast path / sparse miss scoring + optional replacement
                        # weight graph + async GPU scheduled AnyBCQ decode launch!
                        out, _ = self.cache.compute_decider_native(
                            self._native_deciders[layer_id],
                            self.predictor,
                            self.iteration,
                            None,
                        )
                        if prof:
                            t2 = time.perf_counter_ns()
                            self._timing_ns["decode_cache_ns"] += t2 - t1
                        # Immediately publish already-computed next-layer forecast while
                        # layer_id's GPU kernels are still running on the CUDA stream!
                        if has_next:
                            self._future_prefetches += 1
                            self.predictor.advance(self.iteration, layer_id + 1)
                            self.predictor.publish(
                                self.iteration,
                                layer_id + 1,
                                self._future_packet_buf[layer_id],
                                self._future_packet_owner[layer_id],
                            )
                            if prof:
                                self._timing_ns["decode_future_pub_ns"] += (
                                    time.perf_counter_ns() - t2
                                )
                    else:
                        with self.cache.decision_snapshot(layer_id, include_states=False) as (
                            states,
                            snapshot,
                        ):
                            chosen = self._decide_decode_fallback(
                                layer_id,
                                h_buf,
                                logits_buf,
                                w_buf[0],
                                sel_buf,
                                self._decode_bits[layer_id],
                                states,
                                snapshot=snapshot,
                                normalize=norm_topk_prob,
                            )
                            out, _ = self.cache.compute_native(
                                layer_id,
                                h_buf,
                                chosen["weights"],
                                sel_buf[0],
                                self._decode_bits[layer_id][0],
                                self.predictor,
                                self.iteration,
                                None,
                                None,
                                decision=(chosen, snapshot),
                            )
                        if has_next:
                            self._future_prefetches += 1
                            self.predictor.advance(self.iteration, layer_id + 1)
                            self.predictor.publish(
                                self.iteration,
                                layer_id + 1,
                                self._future_packet_buf[layer_id],
                                self._future_packet_owner[layer_id],
                            )
                else:
                    weights_fp16 = topk_weights.to(torch.float16).contiguous()
                    selected = topk_ids.to(torch.int64).contiguous()
                    policy = self.precision_predictors[layer_id]
                    if not self.enable_decider:
                        bits, route_records = policy.predict_actual(
                            hidden, router_logits, selected, route_weights=weights_fp16
                        )
                        self._stage_future_prefetch(layer_id, hidden)
                        out, _ = self.cache.compute_native(
                            layer_id,
                            hidden,
                            weights_fp16[0],
                            selected[0],
                            bits[0],
                            self.predictor,
                            self.iteration,
                            None,
                            None,
                            route_records=route_records,
                        )
                    else:
                        bits = policy.predict_actual(hidden, router_logits, selected)
                        with self.cache.decision_snapshot(layer_id, include_states=False) as (
                            states,
                            snapshot,
                        ):
                            chosen = self._decide_decode_fallback(
                                layer_id,
                                hidden,
                                router_logits,
                                weights_fp16[0],
                                selected,
                                bits,
                                states,
                                snapshot=snapshot,
                                normalize=norm_topk_prob,
                            )
                            out, _ = self.cache.compute_native(
                                layer_id,
                                hidden,
                                chosen["weights"],
                                selected[0],
                                bits[0],
                                self.predictor,
                                self.iteration,
                                None,
                                None,
                                decision=(chosen, snapshot),
                            )
                        if layer_id + 1 < self.num_layers:
                            self._future_prefetches += 1
                            self._prepare_prediction(layer_id + 1, hidden)

            # ==========================================================
            # PREFILL / BATCHED PATH (T > 1)
            # ==========================================================
            else:
                if prof:
                    self._timing_ns["prefill_layer_calls"] += 1
                    t0 = time.perf_counter_ns()

                weights_fp16 = topk_weights.to(torch.float16).contiguous()
                selected = topk_ids.to(torch.int64).contiguous()

                if not self.enable_predictors:
                    self.predictor.advance(self.iteration, layer_id)
                    bits = torch.full_like(selected, 4, dtype=torch.int64)
                else:
                    bits = self.precision_predictors[layer_id].predict_actual(
                        hidden, router_logits, selected
                    )
                    self._stage_future_prefetch(layer_id, hidden)

                if self.enable_runtime_stats:
                    for b_val in (2, 3, 4):
                        cnt = int((bits == b_val).sum().item())
                        if cnt:
                            self._bit_histogram[f"bit_{b_val}"] += cnt

                out = torch.zeros_like(hidden)
                flat = selected.flatten()
                order = torch.argsort(flat, stable=True)
                tokens = torch.div(order, self.top_k, rounding_mode="floor")
                routed_weights = weights_fp16.flatten().index_select(0, order).unsqueeze(-1)
                _idx = flat * 3 + bits.flatten() - 2
                counts = torch.zeros(
                    self.num_experts * 3, dtype=torch.int64, device=hidden.device
                )
                counts.scatter_add_(0, _idx, torch.ones_like(_idx))
                if prof:
                    t1 = time.perf_counter_ns()
                    self._timing_ns["prefill_prep_ns"] += t1 - t0
                self.cache.prefill_native(
                    layer_id,
                    hidden,
                    tokens,
                    routed_weights,
                    out,
                    counts,
                    self.predictor,
                    self.iteration,
                )
                if prof:
                    self._timing_ns["prefill_cache_ns"] += time.perf_counter_ns() - t1

            if layer_id == self.num_layers - 1:
                if self._metrics_out:
                    tmp = Path(self._metrics_out + ".tmp")
                    tmp.write_text(json.dumps(self.metrics(), indent=2))
                    tmp.replace(self._metrics_out)
                if self._profile_out:
                    tmp = Path(self._profile_out + ".tmp")
                    tmp.write_text(json.dumps(self._timing_ns, indent=2))
                    tmp.replace(self._profile_out)

            return out
        except BaseException:
            if self.predictor is not None:
                self.predictor.cancel(self.iteration, layer_id)
            raise

    def metrics(self) -> Dict[str, Any]:
        if self._closed or self.cache is None:
            return {"closed": True, "mode": self.mode}
        decider_stats = dict(self._decider_stats)
        if self.use_native_decider:
            decider_stats.update(self.cache.native_decider_metrics())
        return {
            "mode": self.mode,
            "use_native_decider": self.use_native_decider,
            "use_decode_prep_graphs": self.use_decode_prep_graphs,
            "iteration": self.iteration,
            "prefill_steps": self._prefill_steps,
            "decode_steps": self._decode_steps,
            "norm_hook_calls": self._norm_hook_calls,
            "layer0_early_preds": self._layer0_early_preds,
            "future_prefetches": self._future_prefetches,
            "bit_histogram": dict(self._bit_histogram),
            "decider_stats": decider_stats,
            "cache": self.cache.metrics(),
            "host_provider": self.host_provider.stats(),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._full_decode_runner is not None:
                self._full_decode_runner.close()
                self._full_decode_runner = None
            if self.predictor is not None:
                try:
                    self.predictor.advance(-1, self.num_layers)
                    self.predictor.drain()
                finally:
                    self.predictor.close()
                    self.predictor = None
        finally:
            try:
                if self.cache is not None:
                    self.cache.synchronize()
                    self._native_deciders.clear()
                    if self._layer0_early_owner is not None:
                        self._layer0_early_owner.close()
                        self._layer0_early_owner = None
                    for owner in self._future_packet_owner:
                        if owner is not None:
                            owner.close()
                    self._future_packet_owner.clear()
                    self._decode_prep_graphs.clear()
                    self._nd_weights_graphs.clear()
                    self.cache.close()
                    self.cache = None
            finally:
                if self.host_provider is not None:
                    self.host_provider.close()
                    self.host_provider = None
