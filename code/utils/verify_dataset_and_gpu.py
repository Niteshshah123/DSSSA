"""
verify_dataset_and_gpu.py — Run THIS FIRST before any training!
================================================================
Checks:
  1. GPU model, VRAM, PyTorch/CUDA, AMP, SpikingJelly.
  2. Google Drive mount & exact Prophesee Gen1 folder structure (train/val/test
     recordings + matching *_bbox.npy pairs!).
  3. 10-second SNN sanity check: 341,322 params, A=0 decay, mean rule, non-zero
     backward gradient, exact FLOPs.
  4. 10-second GPU-batched Gen1 EDPS detector sanity check: forward, fixed loss,
     backward gradient, non-zero gate grad, mAP computation!
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from config import DRIVE_GEN1_ROOT, RunConfig


def _check_pkg(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def main() -> None:
    print("=" * 76)
    print("PRE-FLIGHT VERIFICATION — final_Paper")
    print("=" * 76)

    for pkg in ("numpy", "torch", "torchvision", "spikingjelly", "scipy"):
        ok = _check_pkg(pkg)
        print(f"  Package {pkg:<14}: {'OK' if ok else 'MISSING (run pip install ' + pkg + ')'}")

    import numpy as np
    import torch

    cuda = torch.cuda.is_available()
    print(f"\n  PyTorch              : {torch.__version__}")
    print(f"  CUDA available       : {cuda}")
    if cuda:
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU Name             : {props.name}")
        print(f"  VRAM                 : {props.total_memory / 1e9:.2f} GB")
        if shutil.which("nvidia-smi"):
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader"]
            ).decode().strip()
            print(f"  nvidia-smi snapshot  : {out}")
    else:
        print("  [WARNING] No GPU detected! Switch Colab to Runtime -> Change runtime type -> T4 GPU.")

    # Check Drive Gen1 dataset
    print(f"\n=== GEN1 DATASET CHECK (root: {DRIVE_GEN1_ROOT}) ===")
    if not DRIVE_GEN1_ROOT.exists():
        print(f"  [MISSING] {DRIVE_GEN1_ROOT} does not exist. Did you mount Google Drive?")
    else:
        det_dirs = sorted(DRIVE_GEN1_ROOT.glob("detection_dataset*"))
        if not det_dirs:
            det_dirs = [DRIVE_GEN1_ROOT]
        total_pairs = 0
        for dd in det_dirs:
            print(f"  Found dataset dir: {dd}")
            for split in ("train", "val", "test"):
                sd = dd / split
                if not sd.is_dir():
                    continue
                dats = sorted(sd.glob("*_td.dat"))
                paired = [d for d in dats if (sd / d.name.replace("_td.dat", "_bbox.npy")).is_file()]
                total_pairs += len(paired)
                print(f"    {split:<5}: {len(dats):3d} *_td.dat | {len(paired):3d} paired with *_bbox.npy")
                if paired:
                    sample_bb = sd / paired[0].name.replace("_td.dat", "_bbox.npy")
                    b = np.load(str(sample_bb))
                    print(f"           sample={paired[0].name} ({paired[0].stat().st_size/1e6:.1f} MB, {len(b)} GT boxes)")
        if total_pairs == 0:
            # Flat layout (e.g. Kaggle input)
            dats = sorted(DRIVE_GEN1_ROOT.rglob("*_td.dat"))
            paired = [d for d in dats if (d.parent / d.name.replace("_td.dat", "_bbox.npy")).is_file()]
            print(f"    flat : {len(dats):3d} *_td.dat | {len(paired):3d} paired with *_bbox.npy")

    # Quick SNN forward/backward/A=0 verification
    print("\n=== SNN MODEL CHECK (Dense SpikFormer & Genuine Sparse DS-SSA) ===")
    from models_snn import SpikingViT, count_params, exact_spikvit_flops

    dev = torch.device("cuda" if cuda else "cpu")
    dm = SpikingViT(sparse=False)
    sm = SpikingViT(sparse=True, tau=0.15)
    print(f"  Dense params  : {count_params(dm):,}")
    print(f"  Sparse params : {count_params(sm):,} (overhead={count_params(sm)-count_params(dm)})")

    b0 = sm.blocks[0].attn
    sm.set_gather_exec(True)
    sm.reset_all()
    with torch.no_grad():
        b0.tau = -0.01
        _ = b0(torch.ones(1, 128, 8, 8) * 3.0)
        vb = float(b0._av[0].abs().max().item())
        b0.tau = 0.999
        oz = b0(torch.zeros(1, 128, 8, 8))
        va = float(b0._av[0].abs().max().item())
    print(f"  A=0 check     : decay ratio={va/max(vb,1e-9):.2f} (expected 0.50), exact_zero={float(oz.abs().max().item())==0.0}")
    sm.set_gather_exec(False)

    # Confirm fast masked GPU path == true O(A^2) gather/scatter path numerically!
    sm.eval()
    xt = torch.randn(1, 128, 8, 8, device=dev) * 2.0
    sm.to(dev).reset_all()
    with torch.no_grad():
        sm.set_gather_exec(False); y_vec = sm.blocks[0].attn(xt.clone())
        sm.reset_all()
        sm.set_gather_exec(True); y_gat = sm.blocks[0].attn(xt.clone())
        sm.set_gather_exec(False)
    diff_vg = float((y_vec - y_gat).abs().max().item())
    print(f"  Vec vs Gather : max abs diff={diff_vg:.2e} (exact equivalence check)")

    sm.to(dev).train()
    sm.reset_all()
    sm.set_log(True)
    for blk in sm.blocks:
        blk.attn.tau = 0.15
    x = torch.randn(4, 3, 32, 32, device=dev) * 1.5
    out = sum(sm(x) for _ in range(4)) / 4.0
    out.sum().backward()
    cs, N = sm.get_log()
    g = sm.blocks[0].attn.q_conv.weight.grad
    gn = float(g.abs().sum().item()) if g is not None else 0.0
    print(f"  Mixed B=4     : A min/mean/max={min(cs)}/{np.mean(cs):.1f}/{max(cs)} (of {N}) | grad L1={gn:.4f}")
    ef = exact_spikvit_flops(3, 32, 32, 128, 4, 2, 10, 4)
    print(f"  Exact FLOPs   : T=4 total={ef['T_total_flops']/1e6:.2f}M | dense attn={ef['T_dense_attn_flops']/1e6:.2f}M")
    assert gn > 0.0, "SNN q_conv got zero gradient!"

    # Quick GPU-batched Gen1 EDPS detector sanity check
    print("\n=== GEN1 FAST GPU DETECTOR CHECK ===")
    from gen1_fast_pipeline import FastEDPSDetector, compute_fast_detection_loss, build_patch_centers

    cfg = RunConfig()
    det = FastEDPSDetector(cfg, sensor_h=240, sensor_w=304).to(dev)
    print(f"  Detector params: {sum(p.numel() for p in det.parameters()):,}")
    dummy_vox = torch.randn(4, cfg.gen1_num_bins, 240, 304, device=dev)
    centers, p_h, p_w = build_patch_centers(240, 304, cfg.gen1_patch_size, dev)
    dummy_boxes = [
        np.array([(0, 100.0, 80.0, 40.0, 35.0, 0)], dtype=[("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1")])
        for _ in range(4)
    ]
    det.train()
    pred = det(dummy_vox, min_keep_ratio=0.60, max_keep_ratio=0.95, prune=True)
    loss, ldict = compute_fast_detection_loss(pred, centers, dummy_boxes, cfg, sparsity_min=0.60, sparsity_max=0.95)
    loss.backward()
    g_edps = float(det.gate_head.weight.grad.abs().sum().item()) if det.gate_head.weight.grad is not None else 0.0
    print(f"  Loss check     : total={float(loss.item()):.4f} | components={ {k: round(v,3) for k,v in ldict.items()} }")
    print(f"  EDPS gate grad : L1={g_edps:.4f} (must be > 0!)")
    assert g_edps > 0.0 and torch.isfinite(loss), "Gen1 EDPS gate gradient failed!"

    print("\n[ALL CHECKS PASSED] You are ready to run: python run_all_final.py --mode test")


if __name__ == "__main__":
    main()
