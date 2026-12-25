"""Gen1 EDPS detectors with dense or genuinely gathered spiking attention.

This module is intentionally separate from ``gen1_fast_pipeline`` so the
Phase 2 detector and its state-dict layout remain unchanged.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, layer

from config import RunConfig
from models_snn import DenseSpikingSelfAttention, make_atan, make_lif


class Gen1SparseGatherAttention(nn.Module):
    """Gather active EDPS-eligible tokens before Q/K/V and A-by-A attention.

    Q/K/V membrane state is O(N*D). Attention membrane state is kept only for
    the current active index set, as [heads, A, A]. Pair state is carried
    between steps only when both global token indices remain active. A pair
    that becomes inactive is discarded and starts from zero if later revived.
    State values are detached between steps (truncated BPTT across steps).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        tau: float = 0.15,
        mode: str = "absolute",
        ratio: float = 0.5,
        tau_mem: float = 2.0,
        v_th: float = 1.0,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if tau_mem <= 1.0:
            raise ValueError("tau_mem must be > 1 for a nonnegative decay")
        if mode not in {"absolute", "mean", "topk"}:
            raise ValueError(f"Unsupported sparse selection mode: {mode}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.tau = float(tau)
        self.mode = mode
        self.ratio = float(ratio)
        self.tau_mem = float(tau_mem)
        self.v_th = float(v_th)
        self.decay = 1.0 - 1.0 / self.tau_mem
        self.surrogate = make_atan(2.0)

        self.q_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.k_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.v_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.proj_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.proj_bn = layer.BatchNorm2d(dim)

        self._q_state: Dict[int, torch.Tensor] = {}
        self._k_state: Dict[int, torch.Tensor] = {}
        self._v_state: Dict[int, torch.Tensor] = {}
        self._pair_state: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.last_active_counts: List[int] = []
        self.last_attention_pairs: int = 0
        self.last_N: int = 0

    def reset_sparse(self) -> None:
        self._q_state.clear()
        self._k_state.clear()
        self._v_state.clear()
        self._pair_state.clear()
        self.last_active_counts = []
        self.last_attention_pairs = 0

    def _select(self, x_flat: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        # Head-shared selection from input activity, constrained by EDPS.
        activity = x_flat.clamp(0.0, 1.0).mean(dim=-1)
        if self.mode == "absolute":
            selected = activity > self.tau
        elif self.mode == "mean":
            selected = activity > activity.mean(dim=1, keepdim=True)
        else:
            selected = torch.zeros_like(eligible)
            for b in range(x_flat.shape[0]):
                candidates = torch.nonzero(eligible[b], as_tuple=True)[0]
                k = min(candidates.numel(), max(0, int(round(self.ratio * candidates.numel()))))
                if k:
                    local = torch.topk(activity[b, candidates], k=k).indices
                    selected[b, candidates[local]] = True
        return selected & eligible

    def _qkv_spikes(
        self,
        inp: torch.Tensor,
        state: Dict[int, torch.Tensor],
        batch_index: int,
        indices: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor:
        # inp [A,D]. Retain only linear-sized global token membrane state.
        previous = state.get(batch_index)
        if previous is None or previous.shape != (n_tokens, self.dim) or previous.device != inp.device:
            base = torch.zeros((n_tokens, self.dim), dtype=inp.dtype, device=inp.device)
        else:
            base = previous * self.decay
        voltage = base[indices] + inp
        spikes = self.surrogate(voltage - self.v_th)
        next_state = base.detach().clone()
        next_state[indices] = (voltage * (1.0 - spikes.detach())).detach()
        state[batch_index] = next_state
        return spikes

    def _carry_pair_membrane(self, batch_index: int, indices: torch.Tensor) -> torch.Tensor:
        """Return decayed prior state for currently active global token pairs."""
        a = int(indices.numel())
        current = torch.zeros((self.num_heads, a, a), dtype=torch.float32, device=indices.device)
        previous = self._pair_state.get(batch_index)
        if previous is None or a == 0:
            return current
        old_indices, old_membrane = previous
        if old_indices.numel() == 0:
            return current

        # nonzero() indices are ordered. Build an O(N) lookup, then gather only
        # the overlap; no [N,N] state or pair mask is materialized.
        lookup = torch.full((self.last_N,), -1, dtype=torch.long, device=indices.device)
        lookup[old_indices] = torch.arange(old_indices.numel(), device=indices.device)
        positions = lookup[indices]
        valid = positions >= 0
        safe = positions.clamp_min(0)
        overlap = valid[:, None] & valid[None, :]
        prior = old_membrane[:, safe[:, None], safe[None, :]]
        return prior * self.decay * overlap.unsqueeze(0)

    def forward(
        self, x: torch.Tensor, eligible_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"expected [B,D,H,W], got {tuple(x.shape)}")
        bsz, channels, height, width = x.shape
        if channels != self.dim or eligible_mask.shape != (bsz, height * width):
            raise ValueError("feature and EDPS eligibility-mask shapes do not agree")

        # Keep sparse index arithmetic and membrane state FP32-safe under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            n_tokens = height * width
            self.last_N = n_tokens
            flat = xf.flatten(2).transpose(1, 2).contiguous()  # [B,N,D]
            selected = self._select(flat, eligible_mask.bool())
            output = torch.zeros_like(flat)
            self.last_active_counts = selected.sum(dim=1).detach().cpu().tolist()
            self.last_attention_pairs = sum(a * a for a in self.last_active_counts)
            attention_scale = 1.0 / math.sqrt(self.head_dim)

            for b in range(bsz):
                indices = torch.nonzero(selected[b], as_tuple=True)[0]
                a = int(indices.numel())
                if a == 0:
                    for state in (self._q_state, self._k_state, self._v_state):
                        if b in state:
                            state[b] = (state[b] * self.decay).detach()
                    self._pair_state[b] = (
                        indices.detach(),
                        torch.zeros((self.num_heads, 0, 0), device=xf.device),
                    )
                    continue

                # 1x1 convolution is applied only to gathered [A,D] tokens.
                gathered = flat[b, indices].transpose(0, 1).contiguous().view(1, channels, a, 1)
                q_in = self.q_conv(gathered).view(channels, a).transpose(0, 1)
                k_in = self.k_conv(gathered).view(channels, a).transpose(0, 1)
                v_in = self.v_conv(gathered).view(channels, a).transpose(0, 1)
                q = self._qkv_spikes(q_in, self._q_state, b, indices, n_tokens)
                k = self._qkv_spikes(k_in, self._k_state, b, indices, n_tokens)
                v = self._qkv_spikes(v_in, self._v_state, b, indices, n_tokens)

                qh = q.view(a, self.num_heads, self.head_dim).permute(1, 0, 2)
                kh = k.view(a, self.num_heads, self.head_dim).permute(1, 0, 2)
                vh = v.view(a, self.num_heads, self.head_dim).permute(1, 0, 2)
                attn_current = (qh @ kh.transpose(-2, -1)) * attention_scale
                attn_voltage = self._carry_pair_membrane(b, indices) + attn_current
                attn_spikes = self.surrogate(attn_voltage - self.v_th)
                pair_membrane = (attn_voltage * (1.0 - attn_spikes.detach())).detach()
                self._pair_state[b] = (indices.detach().clone(), pair_membrane)
                context = (attn_spikes @ vh).permute(1, 0, 2).contiguous().view(a, channels)
                output[b, indices] = context

            # Projection is linear in N; the pairwise attention above is A^2.
            image = output.transpose(1, 2).reshape(bsz, channels, height, width)
            projected = self.proj_bn(self.proj_conv(image))
            projected = projected * selected.reshape(bsz, 1, height, width).to(projected.dtype)
            return projected, selected


class Gen1SpikingBlock(nn.Module):
    """Spiking attention and pointwise feed-forward block on a spatial grid."""

    def __init__(self, dim: int, attn: nn.Module, tau_mem: float, v_th: float):
        super().__init__()
        self.attn = attn
        self.mlp_conv1 = layer.Conv2d(dim, dim * 2, 1, bias=False)
        self.mlp_bn1 = layer.BatchNorm2d(dim * 2)
        self.mlp_lif1 = make_lif(tau_mem, v_th)
        self.mlp_conv2 = layer.Conv2d(dim * 2, dim, 1, bias=False)
        self.mlp_bn2 = layer.BatchNorm2d(dim)
        self.mlp_lif2 = make_lif(tau_mem, v_th)

    def forward(
        self, x: torch.Tensor, eligible_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, _, height, width = x.shape
        spatial_mask = eligible_mask.reshape(bsz, 1, height, width).to(x.dtype)
        x = x * spatial_mask
        if isinstance(self.attn, Gen1SparseGatherAttention):
            attn_out, selected = self.attn(x, eligible_mask)
        else:
            # Dense attention computes N x N, but discarded EDPS tokens are
            # absent from Q/K/V and cannot contribute to active outputs.
            attn_out = self.attn(x * spatial_mask) * spatial_mask
            selected = eligible_mask
        x = (x + attn_out) * spatial_mask
        mlp = self.mlp_lif1(self.mlp_bn1(self.mlp_conv1(x)))
        mlp = self.mlp_lif2(self.mlp_bn2(self.mlp_conv2(mlp)))
        return (x + mlp) * spatial_mask, selected

    def reset_state(self) -> None:
        if isinstance(self.attn, Gen1SparseGatherAttention):
            self.attn.reset_sparse()


class Gen1SpikingEDPSDetector(nn.Module):
    """Temporal Gen1 detector with EDPS and dense or gather-sparse SNN blocks.

    The ten event bins are sequential inputs to one shared 1-channel stem.
    ``variant`` is either ``"dense"`` or ``"sparse"``. The returned FCOS
    tensors retain all N spatial positions; ``hard_mask`` controls decoding.
    """

    def __init__(
        self,
        cfg: RunConfig,
        sensor_h: int = 240,
        sensor_w: int = 304,
        variant: str = "dense",
        sparse_tau: float = 0.15,
        sparse_mode: str = "absolute",
        sparse_ratio: float = 0.5,
        tau_mem: float = 2.0,
        v_th: float = 1.0,
    ) -> None:
        super().__init__()
        if variant not in {"dense", "sparse"}:
            raise ValueError("variant must be 'dense' or 'sparse'")
        if cfg.gen1_embed_dim % cfg.gen1_num_heads:
            raise ValueError("gen1_embed_dim must be divisible by gen1_num_heads")
        self.cfg = cfg
        self.variant = variant
        self.ps = cfg.gen1_patch_size
        dim = cfg.gen1_embed_dim
        self.nh = math.ceil(sensor_h / self.ps)
        self.nw = math.ceil(sensor_w / self.ps)
        self.N = self.nh * self.nw
        self.pad_h = self.nh * self.ps - sensor_h
        self.pad_w = self.nw * self.ps - sensor_w

        # Same weights are reused at every event-bin step; no Phase 2 weight
        # conversion is assumed for this 1-channel temporal stem.
        self.temporal_stem = nn.Sequential(
            nn.Conv2d(1, dim // 2, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        # Separate Phase 2-compatible 10-bin stem for EDPS scoring. Keeping
        # this branch preserves the existing gate's feature definition while
        # the temporal stem processes one bin at a time for the SNN encoder.
        self.gate_patch_proj = nn.Sequential(
            nn.Conv2d(cfg.gen1_num_bins, dim // 2, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, dim, self.nh, self.nw) * 0.02)

        # EDPS modules retain the Phase 2 feature definitions, without changing
        # FastEDPSDetector or its checkpoint key layout.
        self.act_proj = nn.Sequential(nn.Conv2d(4, 32, 1), nn.GELU())
        self.local_proj = nn.Sequential(nn.Conv2d(dim + 32, 64, 1), nn.GELU())
        k4 = torch.tensor(
            [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("neighbor_kernel", k4.view(1, 1, 3, 3).repeat(64, 1, 1, 1))
        self.gate_head = nn.Conv2d(128, 1, kernel_size=1)
        nn.init.constant_(self.gate_head.bias, 0.5)

        blocks: List[Gen1SpikingBlock] = []
        for _ in range(cfg.gen1_num_layers):
            if variant == "sparse":
                attn: nn.Module = Gen1SparseGatherAttention(
                    dim,
                    cfg.gen1_num_heads,
                    tau=sparse_tau,
                    mode=sparse_mode,
                    ratio=sparse_ratio,
                    tau_mem=tau_mem,
                    v_th=v_th,
                )
            else:
                attn = DenseSpikingSelfAttention(dim, cfg.gen1_num_heads, tau_mem, v_th)
            blocks.append(Gen1SpikingBlock(dim, attn, tau_mem, v_th))
        self.blocks = nn.ModuleList(blocks)

        self.final_norm = nn.LayerNorm(dim)
        self.head_mlp = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Linear(dim // 2, dim // 2), nn.GELU(),
        )
        self.cls_head = nn.Linear(dim // 2, cfg.gen1_num_classes)
        self.obj_head = nn.Linear(dim // 2, 1)
        self.ltrb_head = nn.Linear(dim // 2, 4)
        self.qual_head = nn.Linear(dim // 2, 1)
        nn.init.constant_(self.obj_head.bias, -2.0)
        nn.init.constant_(self.cls_head.bias, -1.0)
        nn.init.constant_(self.ltrb_head.bias, 0.5)

    def _activity_maps(self, vox_pad: torch.Tensor) -> torch.Tensor:
        ps = self.ps
        pos = vox_pad.clamp_min(0.0).sum(dim=1, keepdim=True)
        neg = (-vox_pad.clamp_max(0.0)).sum(dim=1, keepdim=True)
        p_pos = F.avg_pool2d(pos, ps, ps) * (ps * ps)
        p_neg = F.avg_pool2d(neg, ps, ps) * (ps * ps)
        total = p_pos + p_neg
        density = total / float(ps * ps)
        return torch.cat(
            [torch.log1p(total), torch.log1p(p_pos), torch.log1p(p_neg), density], dim=1
        )

    def _edps(self, vox_pad: torch.Tensor, min_keep_ratio: float, max_keep_ratio: float, prune: bool):
        bsz = vox_pad.shape[0]
        # Score EDPS from the 10-bin input, matching the Phase 2 formulation.
        # Match the Phase 2 EDPS feature path: all ten bins are channels for
        # gate scoring, while the SNN branch below sees them sequentially.
        mean_feat = self.gate_patch_proj(vox_pad) + self.pos_embed
        activity = self._activity_maps(vox_pad)
        local = self.local_proj(torch.cat([mean_feat, self.act_proj(activity)], dim=1))
        neighbor = F.conv2d(local, self.neighbor_kernel, padding=1, groups=64)
        gate_logits = self.gate_head(torch.cat([local, neighbor], dim=1)).flatten(1)
        soft_gates = torch.sigmoid(gate_logits)
        if not prune:
            mask = torch.ones((bsz, self.N), dtype=torch.bool, device=vox_pad.device)
        else:
            raw = soft_gates > self.cfg.gen1_gate_threshold
            min_k = min(self.N, max(1, int(round(min_keep_ratio * self.N))))
            max_k = max(min_k, min(self.N, int(round(max_keep_ratio * self.N))))
            mask = raw.clone()
            counts = raw.sum(dim=1)
            for b in range(bsz):
                count = int(counts[b].item())
                if count < min_k:
                    indices = torch.topk(soft_gates[b], k=min_k).indices
                    mask[b] = False
                    mask[b, indices] = True
                elif count > max_k:
                    indices = torch.topk(soft_gates[b], k=max_k).indices
                    mask[b] = False
                    mask[b, indices] = True
        return mask, soft_gates, gate_logits

    def reset_state(self) -> None:
        functional.reset_net(self)
        for block in self.blocks:
            block.reset_state()

    def forward(
        self,
        vox: torch.Tensor,
        min_keep_ratio: float = 0.25,
        max_keep_ratio: float = 0.70,
        prune: bool = True,
    ) -> Dict[str, Any]:
        if vox.ndim != 4:
            raise ValueError(f"expected voxels [B,T,H,W], got {tuple(vox.shape)}")
        if vox.shape[1] != self.cfg.gen1_num_bins:
            raise ValueError(
                f"expected {self.cfg.gen1_num_bins} temporal bins, got {vox.shape[1]}"
            )
        if vox.shape[-2] + self.pad_h != self.nh * self.ps or vox.shape[-1] + self.pad_w != self.nw * self.ps:
            raise ValueError("input sensor dimensions differ from detector construction")
        self.reset_state()
        try:
            if self.pad_h or self.pad_w:
                vox_pad = F.pad(vox, (0, self.pad_w, 0, self.pad_h))
            else:
                vox_pad = vox
            edps_mask, soft_gates, gate_logits = self._edps(
                vox_pad, min_keep_ratio, max_keep_ratio, prune
            )
            bsz = vox.shape[0]
            spatial_mask = edps_mask.reshape(bsz, 1, self.nh, self.nw).to(vox.dtype)
            gate = soft_gates.reshape(bsz, 1, self.nh, self.nw).to(vox.dtype)
            temporal_features = []
            sparse_union = torch.zeros_like(edps_mask)
            active_counts: List[List[List[int]]] = []
            attention_pairs = 0

            for step in range(vox.shape[1]):
                x = self.temporal_stem(vox_pad[:, step:step + 1]) + self.pos_embed
                x = x * gate * spatial_mask
                step_counts: List[List[int]] = []
                for block_index, block in enumerate(self.blocks):
                    x, selected = block(x, edps_mask)
                    if self.variant == "sparse":
                        if block_index == len(self.blocks) - 1:
                            sparse_union |= selected
                        attn = block.attn
                        assert isinstance(attn, Gen1SparseGatherAttention)
                        step_counts.append(list(attn.last_active_counts))
                        attention_pairs += attn.last_attention_pairs
                    else:
                        step_counts.append(edps_mask.sum(dim=1).detach().cpu().tolist())
                active_counts.append(step_counts)
                temporal_features.append(x)

            feature_map = torch.stack(temporal_features, dim=0).mean(dim=0)
            tokens = self.final_norm(feature_map.flatten(2).transpose(1, 2))
            hidden = self.head_mlp(tokens)
            decode_mask = (edps_mask & sparse_union) if self.variant == "sparse" else edps_mask
            return {
                "gate_logits": gate_logits,
                "soft_gates": soft_gates,
                "edps_mask": edps_mask,
                "dsssa_mask": sparse_union if self.variant == "sparse" else edps_mask,
                "hard_mask": decode_mask,
                "cls_logits": self.cls_head(hidden),
                "obj_logits": self.obj_head(hidden).squeeze(-1),
                "ltrb_raw": self.ltrb_head(hidden),
                "qual_logits": self.qual_head(hidden).squeeze(-1),
                "dsssa_active_counts": active_counts,
                "dsssa_attention_pairs": attention_pairs,
            }
        finally:
            # Membrane state persists only inside this ten-step event window.
            self.reset_state()


__all__ = ["Gen1SparseGatherAttention", "Gen1SpikingBlock", "Gen1SpikingEDPSDetector"]
