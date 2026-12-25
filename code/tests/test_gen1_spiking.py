"""Essential CPU smoke tests for the isolated Gen1 Phase 3 architecture."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "code" / "core"
sys.path.insert(0, str(CORE))

from config import RunConfig
from gen1_spiking import Gen1SparseGatherAttention, Gen1SpikingEDPSDetector
from gen1_fast_pipeline import (
    FastEDPSDetector,
    build_patch_centers,
    compute_fast_detection_loss,
)


def small_config() -> RunConfig:
    cfg = RunConfig()
    cfg.gen1_num_bins = 3
    cfg.gen1_patch_size = 16
    cfg.gen1_embed_dim = 32
    cfg.gen1_num_heads = 4
    cfg.gen1_num_layers = 1
    cfg.gen1_num_classes = 2
    cfg.gen1_gate_threshold = 0.5
    return cfg


class Gen1SpikingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_dense_and_sparse_preserve_fcos_shapes_and_spatial_grid(self) -> None:
        cfg = small_config()
        vox = torch.randn(2, 3, 32, 48)
        for variant in ("dense", "sparse"):
            model = Gen1SpikingEDPSDetector(
                cfg, 32, 48, variant=variant, sparse_mode="topk", sparse_ratio=1.0
            )
            pred = model(vox, min_keep_ratio=0.5, max_keep_ratio=0.8)
            self.assertEqual(pred["cls_logits"].shape, (2, 6, 2))
            self.assertEqual(pred["obj_logits"].shape, (2, 6))
            self.assertEqual(pred["ltrb_raw"].shape, (2, 6, 4))
            self.assertEqual(pred["qual_logits"].shape, (2, 6))
            self.assertEqual(pred["edps_mask"].shape, (2, 6))
            for key in ("cls_logits", "obj_logits", "ltrb_raw", "qual_logits", "gate_logits", "soft_gates"):
                self.assertTrue(torch.isfinite(pred[key]).all(), msg=f"non-finite values in {key}")
            self.assertFalse(any(getattr(m, "_pair_state", {}) for m in model.modules()))
            centers, _, _ = build_patch_centers(32, 48, cfg.gen1_patch_size, torch.device("cpu"))
            box_dtype = [("t", "<u8"), ("x", "<f4"), ("y", "<f4"),
                         ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")]
            boxes = [np.array([(0, 8.0, 8.0, 16.0, 16.0, 0)], dtype=box_dtype) for _ in range(2)]
            loss, _ = compute_fast_detection_loss(pred, centers, boxes, cfg, 0.5, 0.8)
            self.assertTrue(torch.isfinite(loss))

    def test_sparse_selection_cannot_reactivate_edps_dropped_tokens(self) -> None:
        attn = Gen1SparseGatherAttention(8, 2, tau=-1.0, mode="absolute")
        x = torch.randn(2, 8, 2, 3)
        eligible = torch.tensor(
            [[True, False, True, False, False, True], [False, True, False, True, False, False]]
        )
        _, selected = attn(x, eligible)
        self.assertTrue(torch.all(selected <= eligible))
        self.assertTrue(torch.equal(selected, eligible))

    def test_sparse_qkv_projection_receives_only_active_tokens(self) -> None:
        attn = Gen1SparseGatherAttention(8, 2, tau=-1.0, mode="absolute")
        x = torch.randn(2, 8, 2, 3)
        eligible = torch.tensor(
            [[True, True, False, False, False, False],
             [False, True, True, True, False, False]]
        )
        projected_token_counts = []
        hook = attn.q_conv.register_forward_hook(
            lambda _module, inputs, _output: projected_token_counts.append(
                inputs[0].shape[-2] * inputs[0].shape[-1]
            )
        )
        try:
            _, selected = attn(x, eligible)
        finally:
            hook.remove()
        self.assertEqual(projected_token_counts, [2, 3])
        self.assertEqual(attn.last_active_counts, [2, 3])
        self.assertEqual(attn.last_attention_pairs, 2 * 2 + 3 * 3)
        self.assertTrue(torch.equal(selected, eligible))

    def test_sparse_attention_state_is_active_pair_sized_and_handles_zero(self) -> None:
        attn = Gen1SparseGatherAttention(8, 2, tau=-1.0, mode="absolute")
        x = torch.ones(1, 8, 2, 3)
        eligible2 = torch.tensor([[True, True, False, False, False, False]])
        _, selected2 = attn(x, eligible2)
        indices2, state2 = attn._pair_state[0]
        self.assertEqual(int(selected2.sum()), 2)
        self.assertEqual(tuple(state2.shape), (2, 2, 2))
        self.assertEqual(indices2.tolist(), [0, 1])
        self.assertEqual(attn.last_attention_pairs, 4)

        eligible3 = torch.tensor([[True, True, True, False, False, False]])
        _, selected3 = attn(x, eligible3)
        _, state3 = attn._pair_state[0]
        self.assertEqual(int(selected3.sum()), 3)
        self.assertEqual(tuple(state3.shape), (2, 3, 3))
        self.assertEqual(attn.last_attention_pairs, 9)
        self.assertLess(state3.numel(), 2 * 6 * 6)

        empty = torch.zeros_like(eligible3)
        out0, selected0 = attn(x, empty)
        self.assertEqual(int(selected0.sum()), 0)
        self.assertTrue(torch.equal(out0, torch.zeros_like(out0)))
        self.assertEqual(tuple(attn._pair_state[0][1].shape), (2, 0, 0))
        attn.reset_sparse()
        self.assertFalse(attn._pair_state)
        self.assertFalse(attn._q_state)

    def test_pair_membrane_carries_only_global_index_overlap(self) -> None:
        attn = Gen1SparseGatherAttention(8, 2, tau=-1.0, mode="absolute")
        attn.last_N = 6
        old_indices = torch.tensor([0, 2])
        old_membrane = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
        )
        attn._pair_state[0] = (old_indices, old_membrane)

        # Token 2 remains active and token 3 enters. Only (2,2) has a previous
        # membrane value; the other three pairs must start at zero.
        carried = attn._carry_pair_membrane(0, torch.tensor([2, 3]))
        self.assertEqual(tuple(carried.shape), (2, 2, 2))
        self.assertTrue(torch.allclose(carried[:, 0, 0], old_membrane[:, 1, 1] * attn.decay))
        self.assertTrue(torch.equal(carried[:, 0, 1:], torch.zeros(2, 1)))
        self.assertTrue(torch.equal(carried[:, 1, :], torch.zeros(2, 2)))

    def test_sparse_forward_has_finite_local_gradients_and_resets_window_state(self) -> None:
        cfg = small_config()
        model = Gen1SpikingEDPSDetector(
            cfg, 32, 48, variant="sparse", sparse_mode="topk", sparse_ratio=1.0
        )
        vox = torch.randn(2, 3, 32, 48, requires_grad=True)
        pred = model(vox, min_keep_ratio=0.5, max_keep_ratio=0.8)
        loss = pred["obj_logits"].square().mean() + pred["cls_logits"].square().mean()
        loss.backward()
        attn = model.blocks[0].attn
        self.assertIsInstance(attn, Gen1SparseGatherAttention)
        self.assertIsNotNone(attn.q_conv.weight.grad)
        self.assertTrue(torch.isfinite(attn.q_conv.weight.grad).all())
        self.assertTrue(torch.isfinite(vox.grad).all())
        self.assertEqual(len(pred["dsssa_active_counts"]), 3)
        self.assertGreater(pred["dsssa_attention_pairs"], 0)
        self.assertFalse(attn._pair_state)
        self.assertFalse(attn._q_state)
        for module in model.modules():
            membrane = getattr(module, "v", 0.0)
            if torch.is_tensor(membrane):
                self.assertEqual(float(membrane.abs().max()), 0.0)
            else:
                self.assertEqual(membrane, 0.0)

    def test_dense_forward_has_finite_gradients_and_resets_lif_state(self) -> None:
        cfg = small_config()
        model = Gen1SpikingEDPSDetector(cfg, 32, 48, variant="dense")
        vox = torch.randn(2, 3, 32, 48, requires_grad=True)
        pred = model(vox, min_keep_ratio=0.5, max_keep_ratio=0.8)
        loss = pred["obj_logits"].square().mean() + pred["cls_logits"].square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(vox.grad).all())
        attn = model.blocks[0].attn
        self.assertIsNotNone(attn.q_conv.weight.grad)
        self.assertTrue(torch.isfinite(attn.q_conv.weight.grad).all())
        for module in model.modules():
            membrane = getattr(module, "v", 0.0)
            if torch.is_tensor(membrane):
                self.assertEqual(float(membrane.abs().max()), 0.0)
            else:
                self.assertEqual(membrane, 0.0)

    def test_dense_spiking_zeroes_edps_discarded_positions(self) -> None:
        cfg = small_config()
        model = Gen1SpikingEDPSDetector(cfg, 32, 48, variant="dense")
        model.eval()
        vox = torch.randn(1, 3, 32, 48)
        pred = model(vox, min_keep_ratio=0.5, max_keep_ratio=0.5)
        dropped = ~pred["edps_mask"]
        self.assertTrue(torch.equal(pred["hard_mask"], pred["edps_mask"]))
        # The decoded predictions remain full-grid; the mask excludes EDPS drops.
        self.assertEqual(pred["obj_logits"].shape, (1, 6))
        self.assertTrue(torch.all(~pred["hard_mask"][dropped]))

    def test_phase2_checkpoints_load_strictly_into_unchanged_baseline(self) -> None:
        cfg = RunConfig()
        model = FastEDPSDetector(cfg, sensor_h=240, sensor_w=304)
        for filename in ("gen1_dense_best.pt", "gen1_edps_best.pt"):
            path = ROOT / "models" / "gen1_edps_vit" / filename
            state = torch.load(path, map_location="cpu", weights_only=True)
            result = model.load_state_dict(state, strict=True)
            self.assertEqual(result.missing_keys, [])
            self.assertEqual(result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
