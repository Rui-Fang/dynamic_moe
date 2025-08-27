"""Dynamic Expert Injection for Phimoe"""

from __future__ import annotations

import re
import types
from typing import Any

import torch
from loguru import logger

from .expert_manager import ExpertManager

try:
    from transformers.models.phimoe.modeling_phimoe import (
        PhimoeForCausalLM,
        PhimoeModel,
        PhimoeSparseMoeBlock,
        sparsemixer,
    )
except Exception:  # pragma: no cover
    PhimoeSparseMoeBlock = object  # type: ignore
    PhimoeForCausalLM = object  # type: ignore
    PhimoeModel = object  # type: ignore

    def sparsemixer(*a, **k):  # type: ignore
        raise RuntimeError("sparsemixer not available; import modeling_phimoe first")


def _find_all_moe_blocks(model) -> list[tuple[int, Any]]:
    """Traverse the model and return a list of (layer_idx, block_sparse_moe_module).
    Compatible entrances: PhimoeForCausalLM / PhimoeModel / objects directly containing layers.
    """
    layers = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers
    if layers is None:
        raise ValueError(
            "Cannot locate model.layers; please provide a PhimoeForCausalLM or PhimoeModel instance"
        )
    moe_blocks = []
    for i, layer in enumerate(layers):
        if hasattr(layer, "block_sparse_moe"):
            moe_blocks.append((i, layer.block_sparse_moe))
    if not moe_blocks:
        raise ValueError("No block_sparse_moe modules found in model")
    return moe_blocks


def _compute_global_id(layer_idx: int, local_eid: int, num_experts: int) -> int:
    return layer_idx * num_experts + local_eid


def _dynamic_forward(self, hidden_states: torch.Tensor):  # type: ignore
    """Replacement for PhimoeSparseMoeBlock.forward

    Keep return structure: (final_hidden_states, router_logits).
    self must provide: gate, num_experts, top_k, router_jitter_noise, input_jitter_noise,
                       _expert_manager, _layer_idx, usage_counter (buffer)
    """
    batch_size, seq_len, hidden_dim = hidden_states.shape
    if self.training and getattr(self, "input_jitter_noise", 0) > 0:
        hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
            1.0 - self.input_jitter_noise, 1.0 + self.input_jitter_noise
        )

    flat = hidden_states.view(-1, hidden_dim)  # [BT, C]
    router_logits = self.gate(flat)  # [BT, E]

    if self.top_k != 2:
        raise ValueError("Current dynamic implementation only supports top_k=2")

    routing_weights, selected_experts = sparsemixer(
        router_logits,
        jitter_eps=self.router_jitter_noise,
        training=self.training,
    )  # shapes: [BT,2], [BT,2]

    final = torch.zeros(
        (flat.size(0), hidden_dim), device=flat.device, dtype=flat.dtype
    )

    # unique experts across both slots
    uniq = torch.unique(selected_experts)
    if uniq.numel() == 0:
        return final.view(batch_size, seq_len, hidden_dim), router_logits

    # Preload all required expert parameters (reduce multi-thread lock contention)
    params_cache: dict[int, dict[str, torch.Tensor]] = {}
    for local_eid in uniq.tolist():
        g_eid = _compute_global_id(self._layer_idx, local_eid, self.num_experts)
        params_cache[local_eid] = self._expert_manager.get_expert(g_eid)

    # Count usage
    with torch.no_grad():
        binc = torch.bincount(uniq, minlength=self.num_experts)
        self.usage_counter[: binc.size(0)] += binc.to(self.usage_counter.device)

    # For each expert aggregate tokens from both slots
    # selected_experts == e -> mask [BT,2] -> nonzero -> (tok_idx, slot)
    for local_eid in uniq.tolist():
        mask_positions = (selected_experts == local_eid).nonzero(
            as_tuple=False
        )  # [N,2]
        if mask_positions.numel() == 0:
            continue
        token_idx = mask_positions[:, 0]
        slot_idx = mask_positions[:, 1]
        tokens = flat[token_idx]  # [N, C]
        gate_w = routing_weights[token_idx, slot_idx].unsqueeze(-1)  # [N,1]
        p = params_cache[local_eid]
        try:
            w1 = p["w1.weight"]
            w2 = p["w2.weight"]
            w3 = p["w3.weight"]
        except KeyError as e:
            raise RuntimeError(
                f"Missing expert parameter local_eid={local_eid} key={e}"
            )
        a1 = torch.nn.functional.linear(tokens, w1)
        a3 = torch.nn.functional.linear(tokens, w3)
        hidden = torch.nn.functional.silu(a1) * a3
        out = torch.nn.functional.linear(hidden, w2) * gate_w
        final.index_add_(0, token_idx, out.to(final.dtype))

    final = final.view(batch_size, seq_len, hidden_dim)
    return final, router_logits


def _make_pre_hook(pattern: str):
    # pattern reserved (currently using fixed experts.<id>.w[123].weight matching)

    def _hook(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):  # type: ignore
        remove_keys = []
        grouped: dict[int, dict[str, torch.Tensor]] = {}
        for k in list(state_dict.keys()):
            if not k.startswith(prefix):
                continue
            tail = k[len(prefix) :]
            m = re.fullmatch(r"experts\.(\d+)\.(w[123])\.weight", tail)
            if not m:
                continue
            eid = int(m.group(1))
            wn = m.group(2)
            grouped.setdefault(eid, {})[f"{wn}.weight"] = state_dict[k]
            remove_keys.append(k)
        if not grouped:
            return
        for local_eid, p in grouped.items():
            g_eid = _compute_global_id(module._layer_idx, local_eid, module.num_experts)  # type: ignore
            module._expert_manager.register_expert(g_eid, p)  # type: ignore
        for k in remove_keys:
            del state_dict[k]
        logger.debug(
            f"[DynamicMoE] Pre-hook: layer={module._layer_idx} registered_experts={len(grouped)} removed_keys={len(remove_keys)}"  # type: ignore
        )

    return _hook


def enable_dynamic_moe(
    model,
    per_layer_max_loaded: int = 8,
    prefer_nixl: bool = True,
    pattern: str | None = None,
):
    """Enable dynamic expert loading.

    Args:
        model: PhimoeForCausalLM / PhimoeModel instance (or an object with .model.layers)
        per_layer_max_loaded: Max desired permanently resident experts per layer; global cache limit = L * value
        prefer_nixl: Whether to prefer the NIXL transfer engine
        pattern: Reserved, currently unused (kept for custom key formats)
    """
    if getattr(model, "_dynamic_moe_enabled", False):
        logger.info("Dynamic MoE already enabled, skip")
        return model

    moe_blocks = _find_all_moe_blocks(model)
    if not moe_blocks:
        raise ValueError("No MoE modules found")
    num_layers = len(moe_blocks)
    first_block = moe_blocks[0][1]
    num_experts = getattr(first_block, "num_experts", None)
    if num_experts is None:
        raise ValueError("Unable to obtain num_experts")
    global_limit = num_layers * per_layer_max_loaded

    device = next(model.parameters()).device
    expert_manager = ExpertManager(
        device=device,
        max_loaded_experts=global_limit,
        use_nixl=prefer_nixl,
    )

    pre_hook = _make_pre_hook(pattern or "")
    replaced = 0
    extracted_after_load = 0
    for layer_idx, block in moe_blocks:
        setattr(block, "_expert_manager", expert_manager)
        setattr(block, "_layer_idx", layer_idx)
        if not hasattr(block, "usage_counter"):
            block.register_buffer(
                "usage_counter",
                torch.zeros(block.num_experts, dtype=torch.long),  # type: ignore
                persistent=False,
            )
        if not hasattr(block, "_static_forward"):
            block._static_forward = block.forward  # type: ignore
        block.forward = types.MethodType(_dynamic_forward, block)  # type: ignore
        replaced += 1
        if not hasattr(block, "_dynamic_pre_hook_registered"):
            block._register_load_state_dict_pre_hook(pre_hook, with_module=True)
            block._dynamic_pre_hook_registered = True  # type: ignore
        if (
            hasattr(block, "experts")
            and isinstance(block.experts, torch.nn.ModuleList)
            and len(block.experts) > 0
        ):
            for local_eid, expert_module in enumerate(block.experts):
                params = {
                    "w1.weight": expert_module.w1.weight.detach().cpu().clone(),
                    "w2.weight": expert_module.w2.weight.detach().cpu().clone(),
                    "w3.weight": expert_module.w3.weight.detach().cpu().clone(),
                }
                g_eid = _compute_global_id(layer_idx, local_eid, block.num_experts)  # type: ignore
                expert_manager.register_expert(g_eid, params)
                extracted_after_load += 1
            block.experts = torch.nn.ModuleList()  # type: ignore

    setattr(model, "_dynamic_moe_enabled", True)
    setattr(model, "_dynamic_expert_manager", expert_manager)
    logger.info("Enable dynamic MoE.")
    logger.info(
        f"layers={num_layers}, experts={num_experts}, upper_limit={global_limit}, replaced={replaced}, extracted layers={extracted_after_load}"
    )

    return model


def disable_dynamic_moe(model, restore_static: bool = False):
    """Disable dynamic mode.

    Args:
        restore_static: If True, attempt to rebuild experts ModuleList from ExpertManager
                        (only meaningful if an experts structure existed before enabling; basic implementation here)
    """
    if not getattr(model, "_dynamic_moe_enabled", False):
        logger.warning("Dynamic MoE not enabled")
        return model
    moe_blocks = _find_all_moe_blocks(model)
    expert_manager: ExpertManager = getattr(model, "_dynamic_expert_manager")
    for layer_idx, block in moe_blocks:
        if hasattr(block, "_static_forward"):
            block.forward = block._static_forward  # type: ignore
        if restore_static:
            ml = torch.nn.ModuleList()
            for local_eid in range(block.num_experts):  # type: ignore
                g_eid = _compute_global_id(layer_idx, local_eid, block.num_experts)  # type: ignore
                if not expert_manager.is_expert_loaded(g_eid):
                    logger.warning(f"Expert {g_eid} not in cache, skip restore")
                    continue
                p = expert_manager.get_expert(g_eid)
                from modeling_phimoe import PhimoeBlockSparseTop2MLP  # 延迟导入

                m = PhimoeBlockSparseTop2MLP(model.config)  # type: ignore
                with torch.no_grad():
                    m.w1.weight.copy_(p["w1.weight"])  # type: ignore
                    m.w2.weight.copy_(p["w2.weight"])  # type: ignore
                    m.w3.weight.copy_(p["w3.weight"])  # type: ignore
                ml.append(m)
            block.experts = ml  # type: ignore
    setattr(model, "_dynamic_moe_enabled", False)
    logger.info("[DynamicMoE] Dynamic mode disabled")
    return model


def get_dynamic_moe_stats(model) -> dict[str, Any]:
    if not getattr(model, "_dynamic_moe_enabled", False):
        return {"enabled": False}
    moe_blocks = _find_all_moe_blocks(model)
    stats = []
    for layer_idx, block in moe_blocks:
        usage = getattr(block, "usage_counter", None)
        stats.append(
            {
                "layer": layer_idx,
                "num_experts": block.num_experts,  # type: ignore
                "usage": usage.tolist() if usage is not None else None,
            }
        )
    expert_manager: ExpertManager = getattr(model, "_dynamic_expert_manager")
    return {
        "enabled": True,
        "cache": expert_manager.get_stats(),
        "layers": stats,
    }


__all__ = [
    "enable_dynamic_moe",
    "disable_dynamic_moe",
    "get_dynamic_moe_stats",
]
