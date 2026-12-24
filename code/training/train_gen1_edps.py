"""
train_gen1_edps.py — Fast GPU-Saturated Prophesee Gen1 EDPS Trainer & Auditor
=============================================================================
Trains & evaluates:
  1. Dense Baseline (prune=False, 285/285 tokens)
  2. Proposed Sparse EDPS (prune=True, dynamic token selection + curriculum)
Reports every single metric reviewers demand:
  - Epoch time, live GPU util %, loss components
  - Real mAP@0.5 & mAP@0.5:0.95 (test split)
  - Retained token mean +/- sample SD, min/max, clamp hits (A=0 check)
  - BOTH naive (E[A]/N)^2 AND exact variance-corrected E[A^2]/N^2 (R3 #3)
  - Ground-truth box & SMALL-OBJECT (<1024 px^2) patch recall vs random (R2, R3 #9)
  - Real measured GPU latency (dense vs sparse)
  - Clean 25 / 50 / 75 / 100 ms temporal window sweep (R3 #8)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from config import DRIVE_GEN1_ROOT, GEN1_CACHE_DIR, OUTPUT_DIR, RunConfig
from gen1_fast_pipeline import (
    FastEDPSDetector,
    FastGen1Dataset,
    build_patch_centers,
    compute_coco_map,
    compute_fast_detection_loss,
    decode_and_nms_batch,
    discover_and_stage_gen1,
    gen1_collate,
)
from models_snn import compute_attention_metrics


def _gpu_util_str() -> str:
    if not torch.cuda.is_available() or shutil.which("nvidia-smi") is None:
        return "CPU"
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=2.0,
        ).decode().strip()
    except Exception:
        return "GPU"


def _seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _curriculum(ep: int, total_ep: int) -> tuple[float, float]:
    p = ep / max(1, total_ep)
    if p < 0.40:
        return 0.65, 0.95
    if p < 0.75:
        t = (p - 0.40) / 0.35
        return 0.65 - t * 0.40, 0.95 - t * 0.35
    return 0.25, 0.60


@torch.no_grad()
def evaluate_detector(
    model: FastEDPSDetector,
    loader: DataLoader,
    centers: torch.Tensor,
    cfg: RunConfig,
    device: torch.device,
    prune: bool = True,
) -> Dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(42)
    preds_w, gts_w = [], []
    kept_counts: List[int] = []
    lats_ms: List[float] = []
    all_rec, sm_rec, rand_all, rand_sm = [], [], [], []
    dropped_all = dropped_sm = 0
    ps = float(cfg.gen1_patch_size)
    cx, cy = centers[:, 0].detach().cpu().numpy(), centers[:, 1].detach().cpu().numpy()

    for vox, batch_boxes, _ in loader:
        vox = vox.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(vox, min_keep_ratio=0.25, max_keep_ratio=0.60, prune=prune)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats_ms.append((time.perf_counter() - t0) * 1000.0 / max(1, vox.shape[0]))

        dets_b = decode_and_nms_batch(pred, centers, cfg)
        mask_np = pred["hard_mask"].detach().cpu().numpy().astype(bool)
        for b, boxes in enumerate(batch_boxes):
            kept_counts.append(int(mask_np[b].sum()))
            preds_w.append(dets_b[b])
            gw = []
            rm = np.zeros(len(mask_np[b]), dtype=bool)
            if mask_np[b].sum() > 0:
                rm[rng.choice(len(mask_np[b]), size=int(mask_np[b].sum()), replace=False)] = True
            for bx in boxes:
                x0, y0, w, h = float(bx["x"]), float(bx["y"]), float(bx["w"]), float(bx["h"])
                x1, y1 = x0 + w, y0 + h
                cid = min(cfg.gen1_num_classes - 1, max(0, int(bx["class_id"])))
                gw.append((cid, [x0, y0, x1, y1]))
                if prune:
                    ov = (cx + ps * 0.5 > x0) & (cx - ps * 0.5 < x1) & (cy + ps * 0.5 > y0) & (cy - ps * 0.5 < y1)
                    if ov.any():
                        ek = float(mask_np[b, ov].mean())
                        rk = float(rm[ov].mean())
                        all_rec.append(ek); rand_all.append(rk)
                        if mask_np[b, ov].sum() == 0:
                            dropped_all += 1
                        if w * h < 1024.0:
                            sm_rec.append(ek); rand_sm.append(rk)
                            if mask_np[b, ov].sum() == 0:
                                dropped_sm += 1
            gts_w.append(gw)

    mp = compute_coco_map(preds_w, gts_w, cfg.gen1_num_classes)
    tm = compute_attention_metrics(kept_counts, model.N)
    return {
        "map": mp,
        "tokens": tm,
        "mean_ms_per_window": float(np.mean(lats_ms)) if lats_ms else 0.0,
        "std_ms_per_window": float(np.std(lats_ms, ddof=1)) if len(lats_ms) > 1 else 0.0,
        "fidelity": {
            "n_boxes_all": len(all_rec),
            "edps_recall_all_pct": 100.0 * float(np.mean(all_rec)) if all_rec else None,
            "rand_recall_all_pct": 100.0 * float(np.mean(rand_all)) if rand_all else None,
            "dropped_all": dropped_all,
            "n_boxes_small": len(sm_rec),
            "edps_recall_small_pct": 100.0 * float(np.mean(sm_rec)) if sm_rec else None,
            "rand_recall_small_pct": 100.0 * float(np.mean(rand_sm)) if rand_sm else None,
            "dropped_small": dropped_sm,
        },
    }


def train_variant(
    name: str,
    prune: bool,
    cfg: RunConfig,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    te_loader: DataLoader,
    sensor_hw: tuple[int, int],
    device: torch.device,
) -> Dict[str, Any]:
    _seed(42)
    model = FastEDPSDetector(cfg, sensor_hw[0], sensor_hw[1]).to(device)
    centers, _, _ = build_patch_centers(sensor_hw[0], sensor_hw[1], cfg.gen1_patch_size, device)
    opt = optim.AdamW(model.parameters(), lr=cfg.gen1_lr, weight_decay=cfg.gen1_weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.gen1_epochs))
    amp_ok = cfg.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_ok)

    best_map = -1.0
    best_state = None
    hist = []
    t_all = time.perf_counter()

    print(f"\n  --- Training Gen1 {name} (prune={prune}, epochs={cfg.gen1_epochs}, params={sum(p.numel() for p in model.parameters()):,}) ---", flush=True)
    for ep in range(1, cfg.gen1_epochs + 1):
        model.train()
        smin, smax = _curriculum(ep - 1, cfg.gen1_epochs) if prune else (1.0, 1.0)
        tot_l, n_b = 0.0, 0
        t0 = time.perf_counter()
        for bi, (vox, boxes, _) in enumerate(tr_loader):
            vox = vox.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_ok):
                pred = model(vox, min_keep_ratio=smin, max_keep_ratio=smax, prune=prune)
                loss, _ = compute_fast_detection_loss(pred, centers, boxes, cfg, smin, smax)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update()
            tot_l += float(loss.item()); n_b += 1
            if bi == max(0, len(tr_loader) // 2):
                mid_gpu = _gpu_util_str()
        sch.step()
        val_res = evaluate_detector(model, va_loader, centers, cfg, device, prune=prune)
        vmap = val_res["map"]["map_50"] or 0.0
        dt = time.perf_counter() - t0
        if vmap >= best_map:
            best_map = vmap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hist.append({"ep": ep, "loss": tot_l / max(1, n_b), "val_map50": vmap, "ret_pct": val_res["tokens"].get("retention_pct", 100.0), "s": dt})
        print(
            f"    [{name}] Ep {ep:02d}/{cfg.gen1_epochs:02d} | loss={tot_l/max(1,n_b):.4f} "
            f"| val_mAP50={vmap:.4f} | ret={val_res['tokens'].get('retention_pct',100):.1f}% "
            f"| {dt:.1f}s | GPU[{locals().get('mid_gpu', _gpu_util_str())}]", flush=True,
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(best_state, OUTPUT_DIR / f"gen1_{name.lower()}_best.pt")

    te_res = evaluate_detector(model, te_loader, centers, cfg, device, prune=prune)
    te_res["train_time_s"] = time.perf_counter() - t_all
    te_res["history"] = hist
    te_res["params"] = sum(p.numel() for p in model.parameters())
    print(
        f"  ==> [{name}] TEST mAP@0.5={te_res['map']['map_50']} | mAP@.5:.95={te_res['map']['map_50_95']} "
        f"| ret={te_res['tokens'].get('retention_pct',100):.2f}% | E[A^2]red={te_res['tokens'].get('exact_EA2_attn_red_pct',0):.2f}% "
        f"| lat={te_res['mean_ms_per_window']:.2f}ms/win", flush=True,
    )
    if prune and te_res["fidelity"]["n_boxes_all"] > 0:
        f = te_res["fidelity"]
        print(f"      Fidelity ALL (n={f['n_boxes_all']}): EDPS={f['edps_recall_all_pct']:.1f}% vs rand={f['rand_recall_all_pct']:.1f}% | dropped={f['dropped_all']}", flush=True)
        if f["n_boxes_small"] > 0:
            print(f"      Fidelity SMALL (n={f['n_boxes_small']}): EDPS={f['edps_recall_small_pct']:.1f}% vs rand={f['rand_recall_small_pct']:.1f}% | dropped={f['dropped_small']}", flush=True)
    return te_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "full"], default="test")
    args = ap.parse_args()
    cfg = RunConfig().apply_mode(args.mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 76, flush=True)
    print(f"GEN1 FAST GPU EDPS PIPELINE | mode={args.mode} | epochs={cfg.gen1_epochs} | device={device}", flush=True)
    print("=" * 76, flush=True)

    splits = discover_and_stage_gen1(
        DRIVE_GEN1_ROOT, GEN1_CACHE_DIR,
        cfg.gen1_max_train_recs, cfg.gen1_max_val_recs, cfg.gen1_max_test_recs,
    )
    if not splits["train"] or not splits["test"]:
        msg = f"No paired Gen1 recordings found in {DRIVE_GEN1_ROOT}."
        print(f"[SKIP] {msg}", flush=True)
        (OUTPUT_DIR / "gen1_results.json").write_text(json.dumps({"available": False, "reason": msg}, indent=2))
        return

    print(f"  Staged recs: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)
    tr_ds = FastGen1Dataset(splits["train"], cfg.gen1_window_ms, cfg.gen1_num_bins, max_windows_per_rec=cfg.gen1_max_windows_per_rec, seed=42, cache_tag="train")
    va_ds = FastGen1Dataset(splits["val"] or splits["test"], cfg.gen1_window_ms, cfg.gen1_num_bins, max_windows_per_rec=max(60, cfg.gen1_max_windows_per_rec // 2), seed=43, cache_tag="val")
    te_ds = FastGen1Dataset(splits["test"], cfg.gen1_window_ms, cfg.gen1_num_bins, max_windows_per_rec=cfg.gen1_max_windows_per_rec, seed=44, cache_tag="test")
    print(f"  Windows: train={len(tr_ds)}, val={len(va_ds)}, test={len(te_ds)} | sensor={tr_ds.H}x{tr_ds.W}", flush=True)

    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), collate_fn=gen1_collate, persistent_workers=(cfg.num_workers > 0))
    tr_l = DataLoader(tr_ds, batch_size=cfg.gen1_batch_size, shuffle=True, **kw)
    va_l = DataLoader(va_ds, batch_size=cfg.gen1_batch_size, shuffle=False, **kw)
    te_l = DataLoader(te_ds, batch_size=cfg.gen1_batch_size, shuffle=False, **kw)

    dense_res = train_variant("Dense", False, cfg, tr_l, va_l, te_l, (tr_ds.H, tr_ds.W), device)
    edps_res = train_variant("EDPS", True, cfg, tr_l, va_l, te_l, (tr_ds.H, tr_ds.W), device)

    # Temporal window sweep (R3 #8) on trained EDPS model
    sweep_rows = []
    ckpt_p = OUTPUT_DIR / "gen1_edps_best.pt"
    if ckpt_p.exists():
        m_sw = FastEDPSDetector(cfg, tr_ds.H, tr_ds.W).to(device)
        m_sw.load_state_dict(torch.load(str(ckpt_p), map_location=device, weights_only=False))
        centers, _, _ = build_patch_centers(tr_ds.H, tr_ds.W, cfg.gen1_patch_size, device)
        print(f"\n  --- Temporal Window Sweep {cfg.gen1_window_sweep_ms} ms ---", flush=True)
        for wm in cfg.gen1_window_sweep_ms:
            ds_w = FastGen1Dataset(splits["test"], wm, cfg.gen1_num_bins, (tr_ds.H, tr_ds.W), max_windows_per_rec=min(200, cfg.gen1_max_windows_per_rec), seed=44)
            dl_w = DataLoader(ds_w, batch_size=cfg.gen1_batch_size, shuffle=False, **kw)
            er = evaluate_detector(m_sw, dl_w, centers, cfg, device, prune=True)
            row = {
                "window_ms": wm, "windows": len(ds_w),
                "map50": er["map"]["map_50"],
                "mean_A": er["tokens"].get("mean_A"),
                "std_A": er["tokens"].get("std_A_sample"),
                "ret_pct": er["tokens"].get("retention_pct"),
                "exact_EA2_red_pct": er["tokens"].get("exact_EA2_attn_red_pct"),
                "ms_per_win": er["mean_ms_per_window"],
            }
            sweep_rows.append(row)
            print(f"    W={wm:5.1f}ms | n={row['windows']:3d} | mAP50={row['map50']} | ret={row['ret_pct']:.1f}% | E[A^2]red={row['exact_EA2_red_pct']:.1f}% | {row['ms_per_win']:.2f}ms/win", flush=True)
        with open(OUTPUT_DIR / "gen1_window_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys())); w.writeheader(); w.writerows(sweep_rows)

    out = {"available": True, "mode": args.mode, "dense": dense_res, "edps": edps_res, "window_sweep": sweep_rows}
    (OUTPUT_DIR / "gen1_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n[SAVED] {OUTPUT_DIR / 'gen1_results.json'}", flush=True)


if __name__ == "__main__":
    main()
