# SPDX-License-Identifier: Apache-2.0
"""AnyBCQ packed binary-code quantization (W2/W3/W4 A16) for SGLang FusedMoE.

Reuses the Thor ordered FP16 LUT/FMA GEMV (decode / single-token) and
vectorized FP16 dequantization + GEMM (prefill / multi-token) CUDA kernels
compiled from PairMoE / moe-optimal shared_cuda.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

_DEFAULT_EXT_DIR = "/home/nolan/lyw/sglang-anybcq-ext"
_NATIVE_MODULE = None
_SHARED_WORKSPACES: Dict[Tuple[int, int, int], Dict[str, torch.Tensor]] = {}


def _load_anybcq_native():
    global _NATIVE_MODULE
    if _NATIVE_MODULE is not None:
        return _NATIVE_MODULE

    ext_dir = os.environ.get("SGLANG_ANYBCQ_EXT_DIR", _DEFAULT_EXT_DIR)
    if ext_dir and Path(ext_dir).is_dir() and ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)

    try:
        _NATIVE_MODULE = importlib.import_module("_resident_cuda")
    except ImportError as exc:
        raise ImportError(
            "Failed to import AnyBCQ native CUDA extension `_resident_cuda`. "
            f"Checked SGLANG_ANYBCQ_EXT_DIR={ext_dir!r}."
        ) from exc
    return _NATIVE_MODULE


def _get_shared_workspace(
    device: torch.device, hidden_size: int, intermediate_size: int
) -> Dict[str, torch.Tensor]:
    key = (device.index if device.index is not None else 0, hidden_size, intermediate_size)
    ws = _SHARED_WORKSPACES.get(key)
    if ws is None:
        partial_elems = max(
            (hidden_size // 64) * (2 * intermediate_size),
            (intermediate_size // 64) * hidden_size,
        )
        ws = {
            "partial": torch.empty(partial_elems, dtype=torch.float16, device=device),
            "gu_1": torch.empty((1, 2 * intermediate_size), dtype=torch.float16, device=device),
            "act_1": torch.empty((1, intermediate_size), dtype=torch.float16, device=device),
            "out_1": torch.empty((1, hidden_size), dtype=torch.float16, device=device),
            "w13_fp16": torch.empty(
                (hidden_size, 2 * intermediate_size), dtype=torch.float16, device=device
            ),
            "w2_fp16": torch.empty(
                (intermediate_size, hidden_size), dtype=torch.float16, device=device
            ),
        }
        _SHARED_WORKSPACES[key] = ws
    return ws


class AnyBCQConfig(QuantizationConfig):
    """Quantization config for AnyBCQ packed MoE experts."""

    def __init__(
        self,
        group_size: int = 128,
        parent_precision: int = 4,
        seed_precision: int = 2,
        precision: Optional[int] = None,
        hf_config: Any = None,
        cache_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        from sglang.srt.layers.quantization.anybcq_mpmoe_cache import (
            get_anybcq_cache_mode,
        )

        env_prec = os.environ.get("SGLANG_ANYBCQ_PRECISION")
        if env_prec is not None:
            precision = int(env_prec)
        self.group_size = int(group_size)
        self.parent_precision = int(parent_precision)
        self.seed_precision = int(seed_precision)
        self.precision = int(precision) if precision is not None else self.parent_precision
        self.hf_config = hf_config
        self.cache_mode = (cache_mode or get_anybcq_cache_mode()).strip().lower()
        if self.precision not in (2, 3, 4) or self.precision > self.parent_precision:
            raise ValueError(
                f"Invalid AnyBCQ precision={self.precision} "
                f"(parent_precision={self.parent_precision})"
            )
        if self.group_size <= 0 or self.group_size % 64 != 0:
            raise ValueError(f"AnyBCQ requires group_size % 64 == 0, got {self.group_size}")

    @classmethod
    def get_name(cls) -> str:
        return "anybcq"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    def get_scaled_act_names(self) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "AnyBCQConfig":
        group_size = cls.get_from_keys_or(config, ["group_size"], default=128)
        parent_precision = cls.get_from_keys_or(config, ["parent_precision"], default=4)
        seed_precision = cls.get_from_keys_or(config, ["seed_precision"], default=2)
        precision = cls.get_from_keys_or(config, ["precision"], default=None)
        hf_config = config.get("hf_config")
        cache_mode = cls.get_from_keys_or(config, ["cache_mode"], default=None)
        return cls(
            group_size=group_size,
            parent_precision=parent_precision,
            seed_precision=seed_precision,
            precision=precision,
            hf_config=hf_config,
            cache_mode=cache_mode,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if isinstance(layer, FusedMoE):
            return AnyBCQFusedMoEMethod(self)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


class AnyBCQFusedMoEMethod(FusedMoEMethodBase):
    """Resident AnyBCQ FusedMoE method using shared_cuda ordered FP16 kernels."""

    def __init__(self, quant_config: AnyBCQConfig):
        super().__init__()
        self.quant_config = quant_config
        self.moe_runner_config: Optional[MoeRunnerConfig] = None
        self.runner = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if params_dtype != torch.float16:
            raise ValueError(
                f"AnyBCQ requires FP16 activations/weights (use dtype='float16'), "
                f"got params_dtype={params_dtype}."
            )
        group_size = self.quant_config.group_size
        bits = self.quant_config.precision
        maxbits = self.quant_config.parent_precision

        if hidden_size % group_size != 0 or intermediate_size_per_partition % group_size != 0:
            raise ValueError(
                f"AnyBCQ requires hidden_size ({hidden_size}) and "
                f"intermediate_size ({intermediate_size_per_partition}) divisible by "
                f"group_size ({group_size})."
            )
        if hidden_size % 64 != 0 or intermediate_size_per_partition % 64 != 0:
            raise ValueError(
                f"AnyBCQ requires hidden_size ({hidden_size}) and "
                f"intermediate_size ({intermediate_size_per_partition}) divisible by 64."
            )

        layer.quant_config = self.quant_config
        layer.anybcq_cache_mode = self.quant_config.cache_mode
        layer.anybcq_hf_config = self.quant_config.hf_config
        layer.anybcq_bits = bits
        layer.anybcq_maxbits = maxbits
        layer.anybcq_group_size = group_size
        layer.anybcq_hidden_size = hidden_size
        layer.anybcq_intermediate_size = intermediate_size_per_partition
        layer.anybcq_w13_alpha_name = f"w13_alpha_{bits}"
        layer.anybcq_w13_beta_name = f"w13_beta_{bits}"
        layer.anybcq_w2_alpha_name = f"w2_alpha_{bits}"
        layer.anybcq_w2_beta_name = f"w2_beta_{bits}"

        # Ensure native extension is importable early during model initialization.
        _load_anybcq_native()

        if layer.anybcq_cache_mode != "resident":
            # Experts are streamed on-demand from NVMe via mpmoe `_cache`;
            # do not allocate 15.6 GiB of resident expert tensors on GPU.
            return

        loader_attrs = dict(extra_weight_attrs)
        loader_attrs["weight_loader"] = self._make_weight_loader(layer)

        specs = [
            (
                "w13_qweight",
                (num_experts, hidden_size // 32, maxbits, 2 * intermediate_size_per_partition),
                torch.int32,
            ),
            (
                layer.anybcq_w13_alpha_name,
                (num_experts, hidden_size // group_size, bits, 2 * intermediate_size_per_partition),
                torch.float16,
            ),
            (
                layer.anybcq_w13_beta_name,
                (num_experts, hidden_size // group_size, 2 * intermediate_size_per_partition),
                torch.float16,
            ),
            (
                "w2_qweight",
                (num_experts, intermediate_size_per_partition // 32, maxbits, hidden_size),
                torch.int32,
            ),
            (
                layer.anybcq_w2_alpha_name,
                (num_experts, intermediate_size_per_partition // group_size, bits, hidden_size),
                torch.float16,
            ),
            (
                layer.anybcq_w2_beta_name,
                (num_experts, intermediate_size_per_partition // group_size, hidden_size),
                torch.float16,
            ),
        ]

        for name, shape, dtype in specs:
            param = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype), requires_grad=False
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, loader_attrs)

    @staticmethod
    def _make_weight_loader(layer: torch.nn.Module):
        def _weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: Optional[int],
        ) -> None:
            if expert_id is None:
                raise ValueError(f"AnyBCQ weight loader requires expert_id for {weight_name}")
            inter = layer.anybcq_intermediate_size
            for local_expert_id in layer._weight_loader_expert_ids(param, expert_id):
                if shard_id == "w1":
                    target = param.data[local_expert_id, ..., :inter]
                elif shard_id == "w3":
                    target = param.data[local_expert_id, ..., inter:]
                elif shard_id == "w2":
                    target = param.data[local_expert_id]
                else:
                    raise ValueError(f"Unsupported AnyBCQ shard_id={shard_id!r} for {weight_name}")
                if target.shape != loaded_weight.shape:
                    raise ValueError(
                        f"AnyBCQ weight shape mismatch for {weight_name} (shard={shard_id}): "
                        f"expected {tuple(target.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                target.copy_(loaded_weight)

        return _weight_loader

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        # Direct kernel consuming StandardTopKOutput with local expert IDs.
        self.runner = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "anybcq_cache_mode", "resident") == "resident":
            return
        from sglang.srt.layers.quantization.anybcq_mpmoe_cache import (
            AnyBCQMPMoERuntime,
        )

        # Initialize the shared 3 GiB UMA ExpertCache + predictors once,
        # BEFORE SGLang measures remaining memory to size KV cache.
        AnyBCQMPMoERuntime.get_or_create(
            hf_config=layer.anybcq_hf_config,
            device=torch.device(f"cuda:{torch.cuda.current_device()}"),
            group_size=layer.anybcq_group_size,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        assert (
            self.moe_runner_config is None or self.moe_runner_config.activation == "silu"
        ), f"AnyBCQ only supports silu activation, got {self.moe_runner_config.activation}"

        hidden_states = dispatch_output.hidden_states
        if hidden_states.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(hidden_states))

        x = hidden_states.contiguous()
        if x.dtype != torch.float16:
            raise ValueError(f"AnyBCQ apply requires float16 hidden_states, got {x.dtype}")

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights

        if getattr(layer, "anybcq_cache_mode", "resident") != "resident":
            from sglang.srt.layers.quantization.anybcq_mpmoe_cache import (
                AnyBCQMPMoERuntime,
            )

            runtime = AnyBCQMPMoERuntime.get_or_create(
                hf_config=layer.anybcq_hf_config,
                device=x.device,
                group_size=layer.anybcq_group_size,
            )
            out = runtime.execute_layer(
                layer.layer_id,
                x,
                topk_output.router_logits,
                topk_weights,
                topk_ids,
            )
            if (
                self.moe_runner_config is not None
                and self.moe_runner_config.routed_scaling_factor is not None
                and self.moe_runner_config.routed_scaling_factor != 1.0
            ):
                out.mul_(self.moe_runner_config.routed_scaling_factor)
            return StandardCombineInput(hidden_states=out)

        num_tokens, hidden_size = x.shape
        intermediate_size = layer.anybcq_intermediate_size
        group_size = layer.anybcq_group_size
        bits = layer.anybcq_bits
        maxbits = layer.anybcq_maxbits

        w13_q = layer.w13_qweight
        w13_a = getattr(layer, layer.anybcq_w13_alpha_name)
        w13_b = getattr(layer, layer.anybcq_w13_beta_name)
        w2_q = layer.w2_qweight
        w2_a = getattr(layer, layer.anybcq_w2_alpha_name)
        w2_b = getattr(layer, layer.anybcq_w2_beta_name)

        native = _load_anybcq_native()
        ws = _get_shared_workspace(x.device, hidden_size, intermediate_size)
        partial = ws["partial"]
        gu_1 = ws["gu_1"]
        act_1 = ws["act_1"]
        out_1 = ws["out_1"]

        if num_tokens == 1:
            row_ids = topk_ids[0].tolist()
            row_weights = topk_weights[0].to(torch.float16).contiguous()
            out = torch.zeros((1, hidden_size), dtype=torch.float16, device=x.device)
            valid_ranks: List[int] = []
            expert_outputs = x.new_empty((len(row_ids), hidden_size))
            valid_count = 0
            for rank, eid in enumerate(row_ids):
                if eid < 0:
                    continue
                native.fixed_official_gemv(
                    x, gu_1, w13_q[eid], w13_a[eid], w13_b[eid], group_size, partial
                )
                native.fixed_activate(gu_1, act_1)
                native.fixed_official_gemv(
                    act_1,
                    expert_outputs[valid_count : valid_count + 1],
                    w2_q[eid],
                    w2_a[eid],
                    w2_b[eid],
                    group_size,
                    partial,
                )
                valid_ranks.append(rank)
                valid_count += 1
            if valid_count > 0:
                if valid_count == len(row_ids) and valid_count <= 8:
                    native.fixed_accumulate(expert_outputs, row_weights, out[0])
                elif valid_count <= 8:
                    w_sel = row_weights[
                        torch.tensor(valid_ranks, device=x.device, dtype=torch.long)
                    ].contiguous()
                    native.fixed_accumulate(expert_outputs[:valid_count], w_sel, out[0])
                else:
                    w_sel = row_weights[
                        torch.tensor(valid_ranks, device=x.device, dtype=torch.long)
                    ]
                    out[0] = (
                        (expert_outputs[:valid_count] * w_sel.unsqueeze(1))
                        .sum(dim=0)
                        .to(torch.float16)
                    )
        else:
            top_k = topk_ids.shape[1]
            flat_ids = topk_ids.reshape(-1)
            flat_wts = topk_weights.reshape(-1).to(torch.float16)
            flat_tok = (
                torch.arange(num_tokens, device=x.device, dtype=torch.long)
                .unsqueeze(1)
                .expand(num_tokens, top_k)
                .reshape(-1)
            )
            valid_mask = flat_ids >= 0
            if not bool(valid_mask.all()):
                flat_ids = flat_ids[valid_mask]
                flat_wts = flat_wts[valid_mask]
                flat_tok = flat_tok[valid_mask]

            out = torch.zeros((num_tokens, hidden_size), dtype=torch.float16, device=x.device)
            if flat_ids.numel() > 0:
                order = torch.argsort(flat_ids, stable=True)
                sorted_ids = flat_ids[order]
                sorted_tok = flat_tok[order]
                sorted_wts = flat_wts[order]
                unique_experts, counts = torch.unique_consecutive(
                    sorted_ids, return_counts=True
                )
                w13_fp16 = ws["w13_fp16"]
                w2_fp16 = ws["w2_fp16"]

                offset = 0
                for eid, cnt in zip(unique_experts.tolist(), counts.tolist()):
                    t_idx = sorted_tok[offset : offset + cnt]
                    t_wts = sorted_wts[offset : offset + cnt]
                    offset += cnt

                    x_e = x.index_select(0, t_idx).contiguous()
                    if cnt == 1:
                        native.fixed_official_gemv(
                            x_e, gu_1, w13_q[eid], w13_a[eid], w13_b[eid], group_size, partial
                        )
                        native.fixed_activate(gu_1, act_1)
                        native.fixed_official_gemv(
                            act_1, out_1, w2_q[eid], w2_a[eid], w2_b[eid], group_size, partial
                        )
                        out_e = out_1
                    else:
                        desc = torch.tensor(
                            [
                                w13_q[eid].data_ptr(),
                                w13_a[eid].data_ptr(),
                                w13_b[eid].data_ptr(),
                                w2_q[eid].data_ptr(),
                                w2_a[eid].data_ptr(),
                                w2_b[eid].data_ptr(),
                            ],
                            dtype=torch.int64,
                            device=x.device,
                        )
                        native.fixed_vector_dequant(
                            w13_fp16, desc, 0, group_size, bits, maxbits
                        )
                        gu_e = torch.mm(x_e, w13_fp16)
                        act_e = x.new_empty((cnt, intermediate_size))
                        native.fixed_activate(gu_e, act_e)
                        native.fixed_vector_dequant(
                            w2_fp16, desc, 1, group_size, bits, maxbits
                        )
                        out_e = torch.mm(act_e, w2_fp16)
                    out.index_add_(0, t_idx, out_e * t_wts.unsqueeze(1))

        if (
            self.moe_runner_config is not None
            and self.moe_runner_config.routed_scaling_factor is not None
            and self.moe_runner_config.routed_scaling_factor != 1.0
        ):
            out.mul_(self.moe_runner_config.routed_scaling_factor)

        return StandardCombineInput(hidden_states=out)
