"""Surgical instrumentation and intervention engine for Inkling2Loop models.

Supports exact bit-identical multi-pass execution on thinkingmachines/TML-d24-varloop-research
and thinkingmachines/Inkling-2-Mini with:
  1. Per-pass Coda-Lens readout (exact logits after every loop pass 1..L)
  2. Per-pass cross-modal attention extraction ("Visual Saccades") over 2D image grids
  3. Per-pass & per-modality MoE Top-K expert routing telemetry (image vs. text vs. query)
  4. Causal key-masking after Pass 1 (hiding image tokens, specific bounding boxes, or text controls)
  5. 1-Pass token freezing (freezing image tokens or prompt tokens at Pass 1 while remaining tokens loop)
  6. Asymmetric prefill vs. decode looping & Forward-Broadcast selective decode looping
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance


@dataclass
class PrefillTrace:
    """Outputs collected from an instrumented multi-pass prefill forward."""

    num_passes: int
    seq_len: int
    image_indices: list[int]
    text_indices: list[int]
    image_grid_hw: tuple[int, int] | None
    # Per-pass coda readout at final token: list of dicts (len = num_passes)
    pass_readouts: list[dict[str, Any]] = field(default_factory=list)
    # Per-pass attention from final token to image tokens: shape (num_passes, num_loop_layers, n_img)
    attn_to_image: np.ndarray | None = None
    # Per-pass total attention mass on [image, text, sink] averaged over looped layers: shape (num_passes, 3)
    attn_mass_breakdown: np.ndarray | None = None
    # Per-pass hidden-state L2 step movement for [image, text, last]: shape (num_passes - 1, 3)
    step_movement: np.ndarray | None = None
    # Per-pass MoE routing overlap (Jaccard vs previous pass) for [image, text, last]: shape (num_passes - 1, 3)
    moe_jaccard_step: np.ndarray | None = None
    # Per-layer MoE routing overlap between pass 1 and pass L for [image, text, last]: shape (num_loop_layers, 3)
    moe_jaccard_1_to_L_by_layer: np.ndarray | None = None
    # Effective active loop FLOPs fraction relative to full L passes
    effective_loop_fraction: float = 1.0


def _ensure_additive_4d_mask(
    mask: torch.Tensor | None,
    q_len: int,
    k_len: int,
    device: torch.device,
    dtype: torch.dtype,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Ensure a 4D additive float attention mask of shape (1, 1, q_len, k_len)."""
    neg_inf = torch.finfo(dtype).min
    if mask is None:
        # Build standard causal mask (for prefill q_len == k_len, or decode q_len=1)
        past_len = k_len - q_len
        q_pos = torch.arange(q_len, device=device) + past_len
        k_pos = torch.arange(k_len, device=device)
        allowed = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
        if sliding_window is not None:
            allowed = allowed & ((q_pos.unsqueeze(1) - k_pos.unsqueeze(0)) < sliding_window)
        out = torch.where(allowed, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), neg_inf, device=device, dtype=dtype))
        return out.unsqueeze(0).unsqueeze(0)
    if mask.dtype == torch.bool:
        return torch.where(mask, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), neg_inf, device=device, dtype=dtype))
    return mask.clone()


def _apply_key_mask(
    causal_mask_mapping: dict[str, torch.Tensor | None],
    masked_key_indices: list[int],
    query_start_idx: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    sliding_window: int,
) -> dict[str, torch.Tensor | None]:
    """Block queries at positions >= query_start_idx from attending to masked_key_indices."""
    if not masked_key_indices:
        return causal_mask_mapping
    neg_inf = torch.finfo(dtype).min
    key_idx_t = torch.tensor(masked_key_indices, device=device, dtype=torch.long)

    patched = dict(causal_mask_mapping)
    for mkey, sw in [("full_attention", None), ("sliding_attention", sliding_window)]:
        base = _ensure_additive_4d_mask(causal_mask_mapping[mkey], seq_len, seq_len, device, dtype, sliding_window=sw)
        # Only mask queries at >= query_start_idx so masked tokens themselves don't get all -inf rows
        base[:, :, query_start_idx:, key_idx_t] = neg_inf
        patched[mkey] = base
    return patched


def bbox_to_patch_indices(
    bbox_norm: list[float],
    grid_hw: tuple[int, int],
    image_indices: list[int],
) -> list[int]:
    """Map a normalized [x0, y0, x1, y1] bounding box to sequence indices of image tokens."""
    H, W = grid_hw
    x0, y0, x1, y1 = bbox_norm
    c0 = max(0, int(math.floor(x0 * W)))
    c1 = min(W, int(math.ceil(x1 * W)))
    r0 = max(0, int(math.floor(y0 * H)))
    r1 = min(H, int(math.ceil(y1 * H)))
    # Ensure at least 1 patch selected
    if c1 <= c0:
        c1 = min(W, c0 + 1)
    if r1 <= r0:
        r1 = min(H, r0 + 1)
    idxs = []
    for r in range(r0, r1):
        for c in range(c0, c1):
            flat = r * W + c
            if flat < len(image_indices):
                idxs.append(image_indices[flat])
    return idxs


def prepare_inputs_and_embeds(
    model: Any,
    processor: Any,
    prompt_text: str,
    image: Any | None = None,
    assistant_prefill: str = "",
    no_cot: bool = True,
) -> dict[str, Any]:
    """Build tokenized inputs + merged multimodal embeddings + exact image token layout.

    When `no_cot=True`, prefills the empty thinking block so the model immediately predicts
    the answer token right after `<|content_text|>` (matching Thinking Machines' no-CoT protocol).
    """
    content: list[dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]

    base_inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    input_ids = base_inputs["input_ids"]

    # Append optional no-CoT skip or explicit CoT prefill tokens directly onto input_ids.
    # Verified from smoke2: apply_chat_template(add_generation_prompt=True) ends right before <|message_model|>.
    extra_str = ""
    decoded_tail = processor.tokenizer.decode(input_ids[0][-8:], skip_special_tokens=False)
    if no_cot:
        if "<|content_text|>" not in decoded_tail:
            if "<|content_thinking|>" in decoded_tail:
                extra_str += "<|end_message|><|message_model|><|content_text|>"
            elif "<|message_model|>" in decoded_tail:
                extra_str += "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
            else:
                extra_str += "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
        if assistant_prefill:
            extra_str += assistant_prefill
    else:
        if assistant_prefill:
            if "<|content_thinking|>" in decoded_tail:
                extra_str += assistant_prefill
            elif "<|message_model|>" in decoded_tail:
                extra_str += "<|content_thinking|>" + assistant_prefill
            else:
                extra_str += "<|message_model|><|content_thinking|>" + assistant_prefill

    if extra_str:
        extra_ids = processor.tokenizer.encode(extra_str, add_special_tokens=False)
        if extra_ids:
            extra_t = torch.tensor([extra_ids], dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, extra_t], dim=1)
            if "attention_mask" in base_inputs and base_inputs["attention_mask"] is not None:
                base_inputs["attention_mask"] = torch.cat(
                    [base_inputs["attention_mask"], torch.ones_like(extra_t)], dim=1
                )

    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in base_inputs.items()}
    inputs["input_ids"] = input_ids.to(device)

    # Merge image features exactly as Inkling2LoopModel.forward does
    with torch.no_grad():
        inputs_embeds = model.model.get_input_embeddings()(inputs["input_ids"])
        image_mask = torch.zeros(inputs["input_ids"].shape[1], dtype=torch.bool, device=device)
        image_grid_hw: tuple[int, int] | None = None

        if inputs.get("pixel_values") is not None:
            img_out = model.model.get_image_features(
                inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True
            )
            image_embeds = torch.cat(img_out.pooler_output).to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = model.model.get_placeholder_mask(
                inputs["input_ids"], inputs_embeds, image_embeds, model.config.image_token_id
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_embeds)
            image_mask = inputs["input_ids"][0] == model.config.image_token_id

            thw = inputs["image_grid_thw"][0].tolist()
            n_img = int(image_mask.sum().item())
            h_raw, w_raw = int(thw[1]), int(thw[2])
            merge = getattr(model.config.vision_config, "spatial_merge_size", 2)
            if h_raw * w_raw == n_img:
                image_grid_hw = (h_raw, w_raw)
            elif (h_raw // merge) * (w_raw // merge) == n_img:
                image_grid_hw = (h_raw // merge, w_raw // merge)
            else:
                side = int(round(math.sqrt(n_img)))
                image_grid_hw = (side, max(1, n_img // max(1, side)))

    image_indices = torch.where(image_mask)[0].tolist()
    text_indices = torch.where(~image_mask)[0].tolist()
    return {
        "inputs": inputs,
        "inputs_embeds": inputs_embeds,
        "image_mask": image_mask,
        "image_indices": image_indices,
        "text_indices": text_indices,
        "image_grid_hw": image_grid_hw,
    }


def _coda_readout_last_token(
    model: Any,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    causal_mask_mapping: dict[str, torch.Tensor | None],
    relative_distance_mapping: dict[str, torch.Tensor],
    position_ids: torch.Tensor,
    processor: Any,
    option_token_ids: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run the frozen post-loop coda (layers 18..23 + final_input + norm + lm_head) on any pass."""
    lm = model.model.language_model
    loop_end = lm.config.loop_layer_index_end
    h = hidden_states
    bs = block_states
    for decoder_layer in lm.layers[loop_end:]:
        new_h = decoder_layer(
            h,
            bs,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=None,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            bs = torch.cat([bs.to(h.device), h.unsqueeze(-2)], dim=-2)
        h = new_h

    h_final = lm.final_input(bs, h)[0]
    h_final = lm.norm(h_final).to(hidden_states.dtype)
    last_h = h_final[:, -1:, :]
    logits = model.lm_head(last_h).float()
    logits = model.logit_softcap(logits)[0, 0]  # (vocab,)

    probs = F.softmax(logits, dim=-1)
    entropy = float(-(probs * (probs.clamp_min(1e-12)).log()).sum().item())
    top_vals, top_ids = torch.topk(probs, k=5)
    top_tokens = [processor.tokenizer.decode([int(tid)]) for tid in top_ids.tolist()]

    out: dict[str, Any] = {
        "top1_id": int(top_ids[0].item()),
        "top1_token": top_tokens[0],
        "top1_prob": float(top_vals[0].item()),
        "top5": list(zip(top_tokens, [float(v) for v in top_vals.tolist()])),
        "entropy": entropy,
    }
    if option_token_ids:
        opt_probs = {k: float(probs[tid].item()) for k, tid in option_token_ids.items()}
        best_opt = max(opt_probs.items(), key=lambda kv: kv[1])[0]
        out["option_probs"] = opt_probs
        out["best_option"] = best_opt
    return out


def _jaccard_topk(idx_a: torch.Tensor, idx_b: torch.Tensor) -> float:
    """Mean per-token Jaccard overlap between two (N, K) expert-index tensors."""
    if idx_a.numel() == 0:
        return float("nan")
    # Broadcast compare (N, K, 1) == (N, 1, K) -> intersection count per token
    inter = (idx_a.unsqueeze(-1) == idx_b.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
    k = float(idx_a.shape[-1])
    union = 2.0 * k - inter
    return float((inter / union.clamp_min(1.0)).mean().item())


@torch.no_grad()
def run_instrumented_prefill(
    model: Any,
    processor: Any,
    prepared: dict[str, Any],
    num_passes: int = 5,
    readout_every_pass: bool = True,
    capture_attn: bool = True,
    capture_moe: bool = True,
    mask_keys_after_pass0: list[int] | None = None,
    freeze_tokens_after_pass0: torch.Tensor | None = None,
    option_token_ids: dict[str, int] | None = None,
) -> PrefillTrace:
    """Execute exact multi-pass prefill with optional causal masking, 1-pass freezing, and full telemetry."""
    lm = model.model.language_model
    cfg = lm.config
    inputs_embeds = prepared["inputs_embeds"]
    attention_mask = prepared["inputs"].get("attention_mask", None)
    image_indices = prepared["image_indices"]
    text_indices = prepared["text_indices"]
    image_grid_hw = prepared["image_grid_hw"]

    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    seq_len = inputs_embeds.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    base_causal_masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    relative_distance_mapping = {
        "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
        "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
    }

    # Prepare masked attention maps for passes >= 1 if requested
    if mask_keys_after_pass0:
        # Query positions after the image block (specifically non-image text/query tokens after image)
        # Ensure we only block queries strictly after max(masked_keys) or non-masked positions
        non_masked_after = [i for i in range(seq_len) if i not in set(mask_keys_after_pass0)]
        q_start = min(non_masked_after) if non_masked_after else seq_len - 1
        # Better: explicitly zero-out masked keys ONLY for query tokens NOT in masked_key_indices
        neg_inf = torch.finfo(dtype).min
        key_idx_t = torch.tensor(mask_keys_after_pass0, device=device, dtype=torch.long)
        q_mask_vec = torch.ones(seq_len, dtype=torch.bool, device=device)
        q_mask_vec[key_idx_t] = False
        # Keep token 0 safe from all-masked rows
        q_mask_vec[0] = False
        q_idx_t = torch.where(q_mask_vec)[0]
        pass_ge1_masks = dict(base_causal_masks)
        for mkey, sw in [("full_attention", None), ("sliding_attention", cfg.sliding_window_size)]:
            m = _ensure_additive_4d_mask(base_causal_masks[mkey], seq_len, seq_len, device, dtype, sliding_window=sw)
            m[:, :, q_idx_t.unsqueeze(1), key_idx_t.unsqueeze(0)] = neg_inf
            pass_ge1_masks[mkey] = m
    else:
        pass_ge1_masks = base_causal_masks

    loop_start = cfg.loop_layer_index_start
    loop_end = cfg.loop_layer_index_end
    num_loop_layers = loop_end - loop_start

    # Hooks for attention & MoE routing inside looped layers
    hooks = []
    cur_pass_attn: list[torch.Tensor] = []
    cur_pass_mass: list[tuple[float, float, float]] = []
    cur_pass_moe: list[torch.Tensor] = []
    recording_active = {"on": False}

    img_idx_t = torch.tensor(image_indices, device=device, dtype=torch.long) if image_indices else None
    txt_idx_t = torch.tensor(text_indices, device=device, dtype=torch.long) if text_indices else None

    if capture_attn:
        def _make_attn_hook():
            def _hook(_mod, _inp, output):
                if not recording_active["on"]:
                    return
                attn_w = output[1]  # (B, H, Q, K)
                if attn_w is None:
                    return
                last_w = attn_w[0, :, -1, :].float()  # (H, K)
                if img_idx_t is not None and img_idx_t.numel() > 0:
                    img_w = last_w[:, img_idx_t].mean(dim=0)  # (n_img,)
                    img_mass = float(last_w[:, img_idx_t].sum(dim=-1).mean().item())
                else:
                    img_w = torch.empty(0, device=device)
                    img_mass = 0.0
                txt_mass = float(last_w[:, txt_idx_t].sum(dim=-1).mean().item()) if txt_idx_t is not None else 0.0
                sink_mass = max(0.0, 1.0 - img_mass - txt_mass)
                cur_pass_attn.append(img_w.detach().cpu())
                cur_pass_mass.append((img_mass, txt_mass, sink_mass))
            return _hook

        for layer in lm.layers[loop_start:loop_end]:
            hooks.append(layer.self_attn.register_forward_hook(_make_attn_hook()))

    if capture_moe:
        def _make_moe_hook():
            def _hook(_mod, _inp, output):
                if not recording_active["on"]:
                    return
                # Inkling2LoopTopKRouter returns (logits, weights, indices)
                indices = output[2].detach().cpu()  # (seq_len, top_k)
                cur_pass_moe.append(indices)
            return _hook

        for layer in lm.layers[loop_start:loop_end]:
            hooks.append(layer.mlp.gate.register_forward_hook(_make_moe_hook()))

    try:
        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        # Prelude (layers 0..5)
        for decoder_layer in lm.layers[:loop_start]:
            new_h = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=base_causal_masks[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=base_causal_masks["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

        pre_loop_hidden, pre_loop_blocks = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_blocks.shape[-2]

        pass_readouts: list[dict[str, Any]] = []
        all_attn_img: list[np.ndarray] = []
        all_attn_mass: list[list[float]] = []
        all_pass_final_h: list[torch.Tensor] = []
        all_pass_moe: list[list[torch.Tensor]] = []

        # Saved pass-0 layer outputs for 1-pass frozen tokens (if freeze_tokens_after_pass0 is set)
        freeze_mask = freeze_tokens_after_pass0.to(device) if freeze_tokens_after_pass0 is not None else None
        pass0_layer_h: list[torch.Tensor] = []
        pass0_boundary_blocks: dict[int, torch.Tensor] = {}

        # Loop Pass 0 (first pass)
        cur_pass_attn.clear()
        cur_pass_mass.clear()
        cur_pass_moe.clear()
        recording_active["on"] = True

        for l_idx, decoder_layer in enumerate(lm.layers[loop_start:loop_end]):
            new_h = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=base_causal_masks[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=base_causal_masks["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                if freeze_mask is not None:
                    pass0_boundary_blocks[l_idx] = block_states[:, freeze_mask, -1:, :].clone()
            hidden_states = new_h
            if freeze_mask is not None:
                pass0_layer_h.append(hidden_states[:, freeze_mask, :].clone())

        recording_active["on"] = False
        all_pass_final_h.append(hidden_states[0].float().cpu())
        if capture_attn and cur_pass_attn:
            all_attn_img.append(torch.stack(cur_pass_attn, dim=0).numpy())
            all_attn_mass.append(np.mean(cur_pass_mass, axis=0).tolist())
        if capture_moe and cur_pass_moe:
            all_pass_moe.append(list(cur_pass_moe))

        if readout_every_pass or num_passes == 1:
            pass_readouts.append(
                _coda_readout_last_token(
                    model, hidden_states, block_states, base_causal_masks, relative_distance_mapping,
                    position_ids, processor, option_token_ids=option_token_ids,
                )
            )

        # Passes 1 .. num_passes - 1
        for loop_idx in range(1, num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden, pre_loop_blocks

            cur_pass_attn.clear()
            cur_pass_mass.clear()
            cur_pass_moe.clear()
            recording_active["on"] = True

            for loop_layer_idx, decoder_layer in enumerate(lm.layers[loop_start:loop_end]):
                messages = lm.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                if freeze_mask is not None:
                    messages = messages.clone()
                    messages[:, freeze_mask] = 0.0
                new_h = decoder_layer(
                    hidden_states,
                    block_states,
                    messages,
                    attention_mask=pass_ge1_masks[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=base_causal_masks["linear_attention"],
                    cache=None,
                    cache_offset=0,
                    position_ids=position_ids,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                    if freeze_mask is not None and loop_layer_idx in pass0_boundary_blocks:
                        block_states = block_states.clone()
                        block_states[:, freeze_mask, -1:, :] = pass0_boundary_blocks[loop_layer_idx]
                hidden_states = new_h
                if freeze_mask is not None:
                    hidden_states = hidden_states.clone()
                    hidden_states[:, freeze_mask, :] = pass0_layer_h[loop_layer_idx]

            recording_active["on"] = False
            all_pass_final_h.append(hidden_states[0].float().cpu())
            if capture_attn and cur_pass_attn:
                all_attn_img.append(torch.stack(cur_pass_attn, dim=0).numpy())
                all_attn_mass.append(np.mean(cur_pass_mass, axis=0).tolist())
            if capture_moe and cur_pass_moe:
                all_pass_moe.append(list(cur_pass_moe))

            if readout_every_pass or loop_idx == num_passes - 1:
                pass_readouts.append(
                    _coda_readout_last_token(
                        model, hidden_states, block_states, base_causal_masks, relative_distance_mapping,
                        position_ids, processor, option_token_ids=option_token_ids,
                    )
                )
    finally:
        for h in hooks:
            h.remove()

    # Compute per-modality step movement ||h_p - h_{p-1}|| / ||h_{p-1}||
    step_move = None
    if len(all_pass_final_h) >= 2:
        rows = []
        for p in range(1, len(all_pass_final_h)):
            h_prev = all_pass_final_h[p - 1]
            h_curr = all_pass_final_h[p]
            rel = (h_curr - h_prev).norm(dim=-1) / h_prev.norm(dim=-1).clamp_min(1e-6)
            img_m = float(rel[image_indices].mean().item()) if image_indices else float("nan")
            txt_m = float(rel[text_indices[:-1]].mean().item()) if len(text_indices) > 1 else float("nan")
            last_m = float(rel[-1].item())
            rows.append([img_m, txt_m, last_m])
        step_move = np.array(rows, dtype=np.float32)

    # Compute per-modality MoE Jaccard overlap across passes
    moe_step = None
    moe_1_to_L = None
    if len(all_pass_moe) >= 2:
        step_rows = []
        for p in range(1, len(all_pass_moe)):
            img_js, txt_js, last_js = [], [], []
            for l_i in range(len(all_pass_moe[p])):
                a, b = all_pass_moe[p - 1][l_i], all_pass_moe[p][l_i]
                if image_indices:
                    img_js.append(_jaccard_topk(a[image_indices], b[image_indices]))
                if len(text_indices) > 1:
                    txt_js.append(_jaccard_topk(a[text_indices[:-1]], b[text_indices[:-1]]))
                last_js.append(_jaccard_topk(a[-1:], b[-1:]))
            step_rows.append([
                float(np.nanmean(img_js)) if img_js else float("nan"),
                float(np.nanmean(txt_js)) if txt_js else float("nan"),
                float(np.nanmean(last_js)),
            ])
        moe_step = np.array(step_rows, dtype=np.float32)

        layer_rows = []
        for l_i in range(len(all_pass_moe[0])):
            a, b = all_pass_moe[0][l_i], all_pass_moe[-1][l_i]
            img_j = _jaccard_topk(a[image_indices], b[image_indices]) if image_indices else float("nan")
            txt_j = _jaccard_topk(a[text_indices[:-1]], b[text_indices[:-1]]) if len(text_indices) > 1 else float("nan")
            last_j = _jaccard_topk(a[-1:], b[-1:])
            layer_rows.append([img_j, txt_j, last_j])
        moe_1_to_L = np.array(layer_rows, dtype=np.float32)

    # Effective loop compute fraction (if some tokens frozen after pass 0)
    if freeze_tokens_after_pass0 is not None and num_passes > 1:
        frac_frozen = float(freeze_tokens_after_pass0.float().mean().item())
        eff_frac = (1.0 + (num_passes - 1) * (1.0 - frac_frozen)) / float(num_passes)
    else:
        eff_frac = 1.0

    return PrefillTrace(
        num_passes=num_passes,
        seq_len=seq_len,
        image_indices=image_indices,
        text_indices=text_indices,
        image_grid_hw=image_grid_hw,
        pass_readouts=pass_readouts,
        attn_to_image=np.stack(all_attn_img, axis=0) if all_attn_img else None,
        attn_mass_breakdown=np.array(all_attn_mass, dtype=np.float32) if all_attn_mass else None,
        step_movement=step_move,
        moe_jaccard_step=moe_step,
        moe_jaccard_1_to_L_by_layer=moe_1_to_L,
        effective_loop_fraction=eff_frac,
    )


def _copy_cache_slot(cache: DynamicCache, src_layer: int, dst_layer: int, last_token_only: bool = False) -> None:
    """Copy KV + short-conv state from src_layer to dst_layer inside DynamicCache."""
    src = cache.layers[src_layer]
    dst = cache.layers[dst_layer]
    if not last_token_only:
        cache.layers[dst_layer] = copy.deepcopy(src)
    else:
        # Append only the newest token's key/value and copy latest conv states
        if hasattr(src, "keys") and src.keys is not None:
            new_k = src.keys[:, :, -1:, :].clone()
            new_v = src.values[:, :, -1:, :].clone()
            if dst.keys is None:
                dst.keys = new_k
                dst.values = new_v
            else:
                dst.keys = torch.cat([dst.keys, new_k], dim=-2)
                dst.values = torch.cat([dst.values, new_v], dim=-2)
        for attr in ("conv_states", "_conv_states", "conv_state", "states"):
            if hasattr(src, attr):
                val = getattr(src, attr)
                if val is not None:
                    setattr(dst, attr, copy.deepcopy(val))
    # Also copy cache-level conv dicts if DynamicCache stores conv states keyed by layer_idx
    for cache_attr in ("conv_states", "_conv_states"):
        if hasattr(cache, cache_attr):
            d = getattr(cache, cache_attr)
            if isinstance(d, dict):
                for k, v in list(d.items()):
                    if k == src_layer:
                        d[dst_layer] = copy.deepcopy(v)
                    elif isinstance(k, tuple) and len(k) >= 1 and k[0] == src_layer:
                        d[(dst_layer,) + k[1:]] = copy.deepcopy(v)
            elif isinstance(d, list) and dst_layer < len(d) and src_layer < len(d):
                d[dst_layer] = copy.deepcopy(d[src_layer])


@torch.no_grad()
def generate_with_loop_policy(
    model: Any,
    processor: Any,
    prepared: dict[str, Any],
    prefill_passes: int = 3,
    decode_passes: int = 3,
    max_new_tokens: int = 96,
    freeze_image_prefill: bool = False,
    selective_mode: str = "none",  # "none" | "entropy" | "random"
    entropy_threshold: float = 0.25,
    random_skip_prob: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Greedy generation supporting asymmetric prefill/decode passes and forward-broadcast selective looping.

    When `selective_mode == "entropy"`, each decode token runs Pass 0 + Coda first; if Pass-0
    output entropy < `entropy_threshold`, it skips Passes 1..(decode_passes-1), forward-broadcasts
    its Pass-0 KV/conv state into later-pass cache slots, and emits the Pass-0 argmax token!
    """
    lm = model.model.language_model
    cfg = lm.config
    loop_start = cfg.loop_layer_index_start
    loop_end = cfg.loop_layer_index_end
    num_loop_layers = loop_end - loop_start
    max_passes = max(prefill_passes, decode_passes)

    inputs_embeds = prepared["inputs_embeds"]
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    seq_len = inputs_embeds.shape[1]
    image_mask = prepared["image_mask"]
    eos_id = cfg.eos_token_id
    rng = np.random.default_rng(seed)

    # Build DynamicCache with enough loop slots for max_passes
    cache = DynamicCache(config=cfg)
    # Trigger layer allocation for num_hidden_layers + (max_passes - 1) * num_loop_layers
    if len(cache.layers) == cfg.num_hidden_layers:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (max_passes - 1)]

    def _run_step(
        step_embeds: torch.Tensor,
        step_passes: int,
        is_prefill: bool,
        allow_selective_exit: bool = False,
    ) -> tuple[int, int, float]:
        """Run one forward step (prefill or 1 decode token), returning (next_token_id, passes_used, pass0_entropy)."""
        past_seen = cache.get_seq_length()
        q_len = step_embeds.shape[1]
        pos_ids = (torch.arange(q_len, device=device) + past_seen).unsqueeze(0)
        mask_kwargs = {
            "config": cfg,
            "inputs_embeds": step_embeds,
            "attention_mask": None,
            "cache": cache,
            "position_ids": pos_ids,
        }
        cmasks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        reldists = {
            "full_attention": get_relative_distance(step_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(step_embeds, cache, is_sliding=True),
        }

        h = step_embeds
        bs = step_embeds.new_zeros(*step_embeds.shape[:-1], 0, step_embeds.shape[-1])
        for layer in lm.layers[:loop_start]:
            nh = layer(
                h, bs,
                attention_mask=cmasks[layer.attention_type],
                relative_distance=reldists[layer.attention_type],
                conv_mask=cmasks["linear_attention"],
                cache=cache, position_ids=pos_ids,
            )
            if layer.is_block_boundary:
                bs = torch.cat([bs.to(h.device), h.unsqueeze(-2)], dim=-2)
            h = nh

        pre_h, pre_bs = h, bs
        n_pre_bs = pre_bs.shape[-2]

        # Pass 0
        pass0_img_h: list[torch.Tensor] = []
        pass0_img_bs: dict[int, torch.Tensor] = {}
        do_img_freeze = is_prefill and freeze_image_prefill and bool(image_mask.any().item())
        for l_i, layer in enumerate(lm.layers[loop_start:loop_end]):
            nh = layer(
                h, bs,
                attention_mask=cmasks[layer.attention_type],
                relative_distance=reldists[layer.attention_type],
                conv_mask=cmasks["linear_attention"],
                cache=cache, position_ids=pos_ids,
            )
            if layer.is_block_boundary:
                bs = torch.cat([bs.to(h.device), h.unsqueeze(-2)], dim=-2)
                if do_img_freeze:
                    pass0_img_bs[l_i] = bs[:, image_mask, -1:, :].clone()
            h = nh
            if do_img_freeze:
                pass0_img_h.append(h[:, image_mask, :].clone())

        # Optional selective early-exit check after Pass 0 during decode
        pass0_entropy = float("nan")
        exited_early = False
        if allow_selective_exit and step_passes > 1 and selective_mode != "none":
            if selective_mode == "random":
                exited_early = bool(rng.random() < random_skip_prob)
            elif selective_mode == "entropy":
                # Peek coda logits without mutating coda cache (use a shallow clone of coda cache or cache=None on 1 token?
                # Note: coda layers need KV cache! So we save coda cache length / clone coda layers before peeking,
                # OR simpler: if exited_early=True we commit the coda cache update; if False we roll back coda cache!)
                coda_backup = [copy.deepcopy(cache.layers[i]) for i in range(loop_end, cfg.num_hidden_layers)]
                ch, cbs = h, bs
                for layer in lm.layers[loop_end:]:
                    nh = layer(
                        ch, cbs,
                        attention_mask=cmasks[layer.attention_type],
                        relative_distance=reldists[layer.attention_type],
                        conv_mask=cmasks["linear_attention"],
                        cache=cache, position_ids=pos_ids,
                    )
                    if layer.is_block_boundary:
                        cbs = torch.cat([cbs.to(ch.device), ch.unsqueeze(-2)], dim=-2)
                    ch = nh
                hf = lm.norm(lm.final_input(cbs, ch)[0]).to(dtype)
                logits0 = model.logit_softcap(model.lm_head(hf[:, -1:, :]).float())[0, 0]
                probs0 = F.softmax(logits0, dim=-1)
                pass0_entropy = float(-(probs0 * probs0.clamp_min(1e-12).log()).sum().item())
                if pass0_entropy < entropy_threshold:
                    exited_early = True
                    # Forward-broadcast Pass-0 KV/conv into unused loop slots 1..(max_passes-1)
                    for l_p in range(1, max_passes):
                        c_off = cfg.num_hidden_layers + (l_p - 1) * num_loop_layers - loop_start
                        for l_i in range(loop_start, loop_end):
                            _copy_cache_slot(cache, l_i, l_i + c_off, last_token_only=True)
                    return int(torch.argmax(logits0).item()), 1, pass0_entropy
                else:
                    # Roll back coda cache so full loop pass runs cleanly into coda
                    for idx_c, layer_i in enumerate(range(loop_end, cfg.num_hidden_layers)):
                        cache.layers[layer_i] = coda_backup[idx_c]

        if exited_early:
            # Random early exit path: forward-broadcast Pass-0 KV/conv into loop slots 1..(max_passes-1)
            for l_p in range(1, max_passes):
                c_off = cfg.num_hidden_layers + (l_p - 1) * num_loop_layers - loop_start
                for l_i in range(loop_start, loop_end):
                    _copy_cache_slot(cache, l_i, l_i + c_off, last_token_only=True)
            passes_used = 1
        else:
            # Run remaining passes 1 .. step_passes - 1
            for l_p in range(1, step_passes):
                prev_bs = bs[..., n_pre_bs + 1 :, :]
                prev_h = h
                h, bs = pre_h, pre_bs
                c_off = cfg.num_hidden_layers + (l_p - 1) * num_loop_layers - loop_start
                for l_i, layer in enumerate(lm.layers[loop_start:loop_end]):
                    msgs = lm.message_input(prev_bs, prev_h, l_i)
                    if do_img_freeze:
                        msgs = msgs.clone()
                        msgs[:, image_mask] = 0.0
                    nh = layer(
                        h, bs, msgs,
                        attention_mask=cmasks[layer.attention_type],
                        relative_distance=reldists[layer.attention_type],
                        conv_mask=cmasks["linear_attention"],
                        cache=cache, cache_offset=c_off, position_ids=pos_ids,
                    )
                    if layer.is_block_boundary:
                        bs = torch.cat([bs.to(h.device), h.unsqueeze(-2)], dim=-2)
                        if do_img_freeze and l_i in pass0_img_bs:
                            bs = bs.clone()
                            bs[:, image_mask, -1:, :] = pass0_img_bs[l_i]
                    h = nh
                    if do_img_freeze:
                        h = h.clone()
                        h[:, image_mask, :] = pass0_img_h[l_i]

            # If step_passes < max_passes (asymmetric prefill/decode), forward-broadcast last executed pass cache
            if step_passes < max_passes:
                src_offset = 0 if step_passes == 1 else (cfg.num_hidden_layers + (step_passes - 2) * num_loop_layers - loop_start)
                for l_p in range(step_passes, max_passes):
                    dst_offset = cfg.num_hidden_layers + (l_p - 1) * num_loop_layers - loop_start
                    for l_i in range(loop_start, loop_end):
                        _copy_cache_slot(cache, l_i + src_offset, l_i + dst_offset, last_token_only=not is_prefill)
            passes_used = step_passes

        # Coda layers (18..23)
        for layer in lm.layers[loop_end:]:
            nh = layer(
                h, bs,
                attention_mask=cmasks[layer.attention_type],
                relative_distance=reldists[layer.attention_type],
                conv_mask=cmasks["linear_attention"],
                cache=cache, position_ids=pos_ids,
            )
            if layer.is_block_boundary:
                bs = torch.cat([bs.to(h.device), h.unsqueeze(-2)], dim=-2)
            h = nh

        hf = lm.norm(lm.final_input(bs, h)[0]).to(dtype)
        logits = model.logit_softcap(model.lm_head(hf[:, -1:, :]).float())[0, 0]
        return int(torch.argmax(logits).item()), passes_used, pass0_entropy

    # Prefill step
    next_id, pre_used, _ = _run_step(inputs_embeds, prefill_passes, is_prefill=True, allow_selective_exit=False)
    # If prefill ran MORE passes than decode (e.g., prefill=3, decode=1), promote the final prefill pass's
    # KV/conv cache into decode Pass 0 so 1-pass decode attends to the rich final-pass prompt representations!
    if prefill_passes > decode_passes and decode_passes == 1:
        src_offset = cfg.num_hidden_layers + (prefill_passes - 2) * num_loop_layers - loop_start
        for l_i in range(loop_start, loop_end):
            _copy_cache_slot(cache, l_i + src_offset, l_i, last_token_only=False)
    generated_ids = [next_id]
    token_passes = [pre_used]
    token_entropies: list[float] = []

    for _ in range(max_new_tokens - 1):
        if next_id == eos_id:
            break
        tok_t = torch.tensor([[next_id]], device=device, dtype=torch.long)
        tok_emb = model.model.get_input_embeddings()(tok_t)
        next_id, p_used, ent0 = _run_step(tok_emb, decode_passes, is_prefill=False, allow_selective_exit=True)
        generated_ids.append(next_id)
        token_passes.append(p_used)
        token_entropies.append(ent0)

    gen_text = processor.tokenizer.decode(generated_ids, skip_special_tokens=False)
    mean_decode_passes = float(np.mean(token_passes[1:])) if len(token_passes) > 1 else float(prefill_passes)
    return {
        "text": gen_text,
        "generated_ids": generated_ids,
        "num_tokens": len(generated_ids),
        "token_passes": token_passes,
        "token_entropies": token_entropies,
        "mean_decode_passes": mean_decode_passes,
        "prefill_passes": prefill_passes,
        "decode_passes": decode_passes,
        "freeze_image_prefill": freeze_image_prefill,
    }
