"""
train_cifar10_and_event.py — Fast GPU SNN Trainer (CIFAR-10 + Ablation + NMNIST)
================================================================================
Covers Reviewer 1, Reviewer 2, and Reviewer 3 (#1, #2, #3, #4, #5, #6, #7):
  - Multi-seed CIFAR-10 (clean 45k/5k/10k split, NO test leakage, NO aug on val)
  - Dense SpikFormer vs Genuine Sparse DS-SSA (exact 341,322 params, 0 overhead)
  - Optional 60-epoch convergence check (full mode)
  - Exact variance-corrected E[A^2]/N^2 vs naive (E[A]/N)^2 (R3 #3)
  - Real GPU & CPU latency (B=1, B=32) + nvidia-smi power + 45nm energy (R3 #1, #7)
  - Threshold sensitivity (tau sweep) + random/top-k/mean ablation (R3 #5)
  - Real event-camera SNN (NMNIST auto-download / DVS128 Gesture if present) (R3 #4)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from config import DATA_DIR, ENERGY_AC_PJ, ENERGY_MAC_PJ, OUTPUT_DIR, RunConfig
from models_snn import SpikingViT, compute_attention_metrics, count_params, exact_spikvit_flops


def seed_all(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stats_sum(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64); n = len(arr)
    if n == 0: return {"n": 0, "mean": None, "std_sample": None, "ci95_low": None, "ci95_high": None}
    m = float(arr.mean()); sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    tc = float(scipy_stats.t.ppf(0.975, df=n - 1)) if (HAS_SCIPY and n > 1) else {1: 12.706, 2: 4.303, 3: 3.182}.get(n - 1, 1.96)
    h = (tc * sd / math.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "values": [float(v) for v in arr], "mean": m, "std_sample": sd, "ci95_low": m - h, "ci95_high": m + h}


def paired_t(a: List[float], b: List[float]) -> Dict[str, Any]:
    if len(a) != len(b) or len(a) < 2:
        return {"available": False}
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0.0:
        return {"available": True, "mean_diff": md, "t_stat": 0.0 if md == 0 else float("inf"), "p_value": None}
    t = md / (sd / math.sqrt(len(d)))
    p = float(scipy_stats.ttest_rel(a, b).pvalue) if HAS_SCIPY else None
    return {"available": True, "mean_diff": md, "std_diff": sd, "t_stat": float(t), "p_value": p}


class PowerSampler:
    def __init__(self, interval: float = 0.05):
        self.interval = interval; self.w: List[float] = []
        self._stop = threading.Event(); self._t = None
        self.ok = torch.cuda.is_available() and (shutil.which("nvidia-smi") is not None)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=2.0,
                ).decode().strip().splitlines()
                if out:
                    v = float(out[0].strip())
                    if math.isfinite(v) and v > 0: self.w.append(v)
            except Exception: pass
            time.sleep(self.interval)

    def start(self):
        if self.ok:
            self.w = []; self._stop.clear()
            self._t = threading.Thread(target=self._run, daemon=True); self._t.start()

    def stop(self) -> Dict[str, Any]:
        if not self.ok or self._t is None: return {"available": False}
        self._stop.set(); self._t.join(timeout=3.0)
        if not self.w: return {"available": False}
        return {"available": True, "n": len(self.w), "mean_w": float(np.mean(self.w)), "std_w": float(np.std(self.w, ddof=1)) if len(self.w) > 1 else 0.0}


def profile_latency(model: SpikingViT, shape: tuple[int, ...], T: int, dev: torch.device, runs: int = 80, warm: int = 12) -> Dict[str, Any]:
    model = model.to(dev).eval(); x = torch.randn(*shape, device=dev)
    with torch.no_grad():
        for _ in range(warm):
            model.reset_all()
            for _ in range(T): _ = model(x)
            model.reset_all()
            if dev.type == "cuda": torch.cuda.synchronize()
    ps = PowerSampler() if dev.type == "cuda" else None
    if ps: ps.start()
    lats = []
    with torch.no_grad():
        for _ in range(runs):
            if dev.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(T): _ = model(x)
            model.reset_all()
            if dev.type == "cuda": torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
    pw = ps.stop() if ps else {"available": False}
    mm = float(np.mean(lats))
    out = {"device": str(dev), "B": shape[0], "T": T, "runs": runs, "mean_ms": mm,
           "std_ms_within_run": float(np.std(lats, ddof=1)) if len(lats) > 1 else 0.0,
           "median_ms": float(np.median(lats)), "p95_ms": float(np.percentile(lats, 95)), "power": pw}
    if pw.get("available"): out["board_energy_mJ_per_call"] = pw["mean_w"] * (mm / 1000.0) * 1000.0
    return out


def get_cifar_loaders(cfg: RunConfig, seed: int):
    norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    t_tr = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    t_ev = transforms.Compose([transforms.ToTensor(), norm])
    rt = str(DATA_DIR / "cifar10")
    tr_f = datasets.CIFAR10(rt, train=True, download=True, transform=t_tr)
    va_f = datasets.CIFAR10(rt, train=True, download=False, transform=t_ev)
    te_f = datasets.CIFAR10(rt, train=False, download=True, transform=t_ev)
    g = torch.Generator().manual_seed(seed)
    pm = torch.randperm(len(tr_f), generator=g).tolist()
    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=(cfg.num_workers > 0 and os.name != "nt"))
    return (
        DataLoader(Subset(tr_f, pm[cfg.cifar_val_size:]), cfg.cifar_batch_size, shuffle=True, **kw),
        DataLoader(Subset(va_f, pm[:cfg.cifar_val_size]), cfg.cifar_batch_size, shuffle=False, **kw),
        DataLoader(te_f, cfg.cifar_batch_size, shuffle=False, **kw),
    )


def eval_snn(m: SpikingViT, loader: DataLoader, T: int, dev: torch.device, amp: bool, is_seq: bool = False, log: bool = False) -> Dict[str, Any]:
    m.eval()
    if log: m.set_log(True)
    c = tot = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            m.reset_all(); ts = x.shape[1] if is_seq else T; out = 0
            with torch.amp.autocast("cuda", enabled=amp):
                for t in range(ts):
                    out = out + m(x[:, t] if is_seq else x)
            c += int(((out / float(ts)).argmax(1) == y).sum().item()); tot += int(y.size(0))
    m.reset_all()
    r: Dict[str, Any] = {"acc": 100.0 * c / max(1, tot)}
    if log:
        cs, N = m.get_log(); m.set_log(False)
        r["tok"] = compute_attention_metrics(cs, N)
        r["rates"] = m.spike_rates()
    return r


def train_snn(label: str, m: SpikingViT, tr_l, va_l, te_l, epochs: int, seed: int, T: int, lr: float, wd: float, dev: torch.device, amp: bool, is_seq: bool = False, keep_state: bool = False) -> Dict[str, Any]:
    seed_all(seed); m = m.to(dev)
    opt = optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    bv, be, bst, hist = -1.0, -1, None, []
    t_all = time.perf_counter()
    for ep in range(1, epochs + 1):
        m.train(); rl = ns = 0; t0 = time.perf_counter()
        for x, y in tr_l:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True); m.reset_all()
            ts = x.shape[1] if is_seq else T; out = 0
            with torch.amp.autocast("cuda", enabled=amp):
                for t in range(ts):
                    out = out + m(x[:, t] if is_seq else x)
                loss = crit(out / float(ts), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); m.reset_all()
            rl += float(loss.item()) * int(y.size(0)); ns += int(y.size(0))
        sch.step()
        va = eval_snn(m, va_l, T, dev, amp, is_seq, False)["acc"]
        if va > bv:
            bv, be, bst = va, ep, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        dt = time.perf_counter() - t0
        hist.append({"ep": ep, "loss": rl / max(1, ns), "val": va, "s": dt})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    [{label} | s={seed}] Ep {ep:02d}/{epochs:02d} | loss={rl/max(1,ns):.4f} | val={va:.2f}% (best={bv:.2f}%) | {dt:.1f}s", flush=True)
    if bst: m.load_state_dict({k: v.to(dev) for k, v in bst.items()})
    te = eval_snn(m, te_l, T, dev, amp, is_seq, True)
    tm = te["tok"]
    print(f"  ==> [{label} | s={seed}] TEST={te['acc']:.2f}% | ret={tm.get('retention_pct',0):.2f}% | E[A^2]red={tm.get('exact_EA2_attn_red_pct',0):.2f}% | A=0={tm.get('zero_pct',0):.2f}% | {time.perf_counter()-t_all:.1f}s", flush=True)
    res = {"label": label, "seed": seed, "epochs": epochs, "params": count_params(m), "best_val": bv, "best_ep": be,
           "test_acc": te["acc"], "tok": tm, "rates": te["rates"], "train_s": time.perf_counter() - t_all, "hist": hist}
    if keep_state: res["_state"] = bst
    return res


class _EvtWrap(torch.utils.data.Dataset):
    def __init__(self, ds, idxs): self.ds, self.idxs = ds, idxs
    def __len__(self): return len(self.idxs)
    def __getitem__(self, i):
        fr, lb = self.ds[self.idxs[i]]
        x = torch.as_tensor(fr, dtype=torch.float32)
        if x.ndim == 3: x = x.unsqueeze(0)
        if x.shape[-2:] != (32, 32): x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        mx = x.max()
        if mx > 0: x = x / mx
        return x, int(lb)


def run_event_snn(cfg: RunConfig, dev: torch.device, amp: bool) -> Dict[str, Any]:
    print("\n" + "=" * 76 + f"\nREAL EVENT-CAMERA SNN (NMNIST, {len(cfg.event_seeds)} seeds x {cfg.event_epochs} ep)\n" + "=" * 76, flush=True)
    try:
        from spikingjelly.datasets.n_mnist import NMNIST
        rt = str(DATA_DIR / "nmnist")
        os.makedirs(rt, exist_ok=True)
        tr_f = NMNIST(rt, train=True, data_type="frame", frames_number=cfg.event_frames_T, split_by="number")
        te_f = NMNIST(rt, train=False, data_type="frame", frames_number=cfg.event_frames_T, split_by="number")
    except Exception as exc:
        print(f"  [WARN] SpikingJelly NMNIST failed ({exc}); trying tonic fallback ...", flush=True)
        try:
            import sys
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tonic"], stdout=subprocess.DEVNULL)
            import tonic, tonic.transforms as tt
            rt = str(DATA_DIR / "nmnist_tonic")
            os.makedirs(rt, exist_ok=True)
            tf = tt.ToFrame(sensor_size=tonic.datasets.NMNIST.sensor_size, n_time_bins=cfg.event_frames_T)
            tr_f = tonic.datasets.NMNIST(save_to=rt, train=True, transform=tf)
            te_f = tonic.datasets.NMNIST(save_to=rt, train=False, transform=tf)
        except Exception as exc2:
            print(f"  [SKIP] NMNIST unavailable: {exc2}", flush=True)
            return {"available": False, "reason": str(exc2)}
    rng = random.Random(42)
    idx = list(range(len(tr_f))); rng.shuffle(idx); idx = idx[:cfg.event_max_train]
    nv = max(100, int(0.15 * len(idx)))
    tidx = list(range(len(te_f))); rng.shuffle(tidx); tidx = tidx[:cfg.event_max_test]
    tr_l = DataLoader(_EvtWrap(tr_f, idx[nv:]), cfg.event_batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    va_l = DataLoader(_EvtWrap(tr_f, idx[:nv]), cfg.event_batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    te_l = DataLoader(_EvtWrap(te_f, tidx), cfg.event_batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    dr, sr = [], []
    for sd in cfg.event_seeds:
        dr.append(train_snn("NMNIST-Dense", SpikingViT(2, 10, cfg.embed_dim, cfg.num_blocks, cfg.num_heads, False), tr_l, va_l, te_l, cfg.event_epochs, sd, cfg.event_frames_T, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp, True))
        sr.append(train_snn("NMNIST-DS-SSA", SpikingViT(2, 10, cfg.embed_dim, cfg.num_blocks, cfg.num_heads, True, cfg.event_dsssa_tau), tr_l, va_l, te_l, cfg.event_epochs, sd, cfg.event_frames_T, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp, True))
    ld = profile_latency(SpikingViT(2, 10, sparse=False), (1, 2, 32, 32), cfg.event_frames_T, dev, 30 if cfg.mode == "test" else 80)
    ls = profile_latency(SpikingViT(2, 10, sparse=True, tau=cfg.event_dsssa_tau), (1, 2, 32, 32), cfg.event_frames_T, dev, 30 if cfg.mode == "test" else 80)
    return {"available": True, "dataset": "NMNIST", "dense_runs": dr, "sparse_runs": sr,
            "dense_sum": stats_sum([r["test_acc"] for r in dr]), "sparse_sum": stats_sum([r["test_acc"] for r in sr]),
            "ttest": paired_t([r["test_acc"] for r in sr], [r["test_acc"] for r in dr]),
            "lat_dense_b1": ld, "lat_sparse_b1": ls}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "full"], default="test")
    args = ap.parse_args()
    cfg = RunConfig().apply_mode(args.mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True); DATA_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg.use_amp and (dev.type == "cuda")

    print("=" * 76, flush=True)
    print(f"CIFAR-10 + ABLATION + EVENT SNN | mode={args.mode} | B={cfg.cifar_batch_size} | AMP={amp} | dev={dev}", flush=True)
    print("=" * 76, flush=True)

    # 1. Event-camera SNN (NMNIST)
    evt_res = run_event_snn(cfg, dev, amp)
    (OUTPUT_DIR / "event_snn_results.json").write_text(json.dumps(evt_res, indent=2, default=str))

    # 2. Multi-seed CIFAR-10
    print("\n" + "=" * 76 + f"\nCIFAR-10 MULTI-SEED ({len(cfg.seeds)} seeds x {cfg.cifar_epochs} ep)\n" + "=" * 76, flush=True)
    dr, sr = [], []
    saved_d = saved_s = None
    for sd in cfg.seeds:
        tr_l, va_l, te_l = get_cifar_loaders(cfg, sd)
        rd = train_snn("Dense-SpikFormer", SpikingViT(3, 10, cfg.embed_dim, cfg.num_blocks, cfg.num_heads, False), tr_l, va_l, te_l, cfg.cifar_epochs, sd, cfg.snn_time_steps, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp, False, keep_state=(saved_d is None))
        if saved_d is None: saved_d = rd.pop("_state", None)
        dr.append(rd)
        rs = train_snn("Sparse-DS-SSA", SpikingViT(3, 10, cfg.embed_dim, cfg.num_blocks, cfg.num_heads, True, cfg.dsssa_tau), tr_l, va_l, te_l, cfg.cifar_epochs, sd, cfg.snn_time_steps, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp, False, keep_state=(saved_s is None))
        if saved_s is None: saved_s = rs.pop("_state", None)
        sr.append(rs)

    long_res = {}
    if cfg.cifar_long_epochs > 0:
        tr_l, va_l, te_l = get_cifar_loaders(cfg, 42)
        long_res["dense"] = train_snn("Dense-Long", SpikingViT(sparse=False), tr_l, va_l, te_l, cfg.cifar_long_epochs, 42, cfg.snn_time_steps, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp)
        long_res["sparse"] = train_snn("DS-SSA-Long", SpikingViT(sparse=True, tau=cfg.dsssa_tau), tr_l, va_l, te_l, cfg.cifar_long_epochs, 42, cfg.snn_time_steps, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp)

    dm_p, sm_p = SpikingViT(sparse=False), SpikingViT(sparse=True, tau=cfg.dsssa_tau)
    if saved_d: dm_p.load_state_dict(saved_d)
    if saved_s: sm_p.load_state_dict(saved_s)
    n_runs = 20 if cfg.mode == "test" else 100
    # Benchmark BOTH vectorized masked GPU AND genuine O(A^2) gather/scatter execution!
    sm_p.set_gather_exec(False)
    lats = {
        "dense_gpu_b1": profile_latency(dm_p, (1, 3, 32, 32), cfg.snn_time_steps, dev, n_runs),
        "sparse_masked_gpu_b1": profile_latency(sm_p, (1, 3, 32, 32), cfg.snn_time_steps, dev, n_runs),
        "dense_gpu_b32": profile_latency(dm_p, (32, 3, 32, 32), cfg.snn_time_steps, dev, max(10, n_runs // 2)),
        "sparse_masked_gpu_b32": profile_latency(sm_p, (32, 3, 32, 32), cfg.snn_time_steps, dev, max(10, n_runs // 2)),
    }
    sm_p.set_gather_exec(True)
    lats["sparse_gather_gpu_b1"] = profile_latency(sm_p, (1, 3, 32, 32), cfg.snn_time_steps, dev, n_runs)
    if dev.type == "cuda":
        lats["dense_cpu_b1"] = profile_latency(dm_p, (1, 3, 32, 32), cfg.snn_time_steps, torch.device("cpu"), 15, 3)
        lats["sparse_gather_cpu_b1"] = profile_latency(sm_p, (1, 3, 32, 32), cfg.snn_time_steps, torch.device("cpu"), 15, 3)
    sm_p.set_gather_exec(False)
    # Keep alias for report generator backwards compatibility
    lats["sparse_gpu_b1"] = lats["sparse_gather_gpu_b1"]
    st0 = sr[0]["tok"]; sr0 = max(0.01, sr[0]["rates"].get("mean_input_spike_rate", 0.2))
    ef = exact_spikvit_flops(3, 32, 32, cfg.embed_dim, cfg.num_heads, cfg.num_blocks, 10, cfg.snn_time_steps)
    d_ops = ef["T_dense_attn_flops"] / 2.0
    s_ops = cfg.snn_time_steps * cfg.num_blocks * 2.0 * st0.get("E_A2_exact", 64 ** 2) * cfg.embed_dim
    energy = {"dense_fp_mac_mJ": d_ops * ENERGY_MAC_PJ * 1e-9, "dense_snn_sop_mJ": d_ops * sr0 * ENERGY_AC_PJ * 1e-9,
              "sparse_snn_sop_mJ": s_ops * sr0 * ENERGY_AC_PJ * 1e-9, "spike_rate": sr0,
              "sparse_vs_dense_snn_pct": 100.0 * (1.0 - s_ops / max(1.0, d_ops))}

    cifar_out = {"mode": args.mode, "exact_flops": ef, "dense_runs": dr, "sparse_runs": sr,
                 "dense_sum": stats_sum([r["test_acc"] for r in dr]), "sparse_sum": stats_sum([r["test_acc"] for r in sr]),
                 "ttest": paired_t([r["test_acc"] for r in sr], [r["test_acc"] for r in dr]),
                 "long": long_res, "lats": lats, "energy": energy}
    (OUTPUT_DIR / "cifar10_results.json").write_text(json.dumps(cifar_out, indent=2, default=str))

    # 3. Ablation (R3 #5)
    print("\n" + "=" * 76 + "\nTHRESHOLD SENSITIVITY & PRUNING ABLATION (R3 #5)\n" + "=" * 76, flush=True)
    tr_l, va_l, te_l = get_cifar_loaders(cfg, 42)
    target_r = max(0.05, min(0.95, st0.get("retention_pct", 50.0) / 100.0))
    m_ab = SpikingViT(sparse=True, tau=cfg.dsssa_tau).to(dev)
    if saved_s: m_ab.load_state_dict({k: v.to(dev) for k, v in saved_s.items()})
    tau_rows, inf_rows, tr_rows = [], [], []
    for tau in cfg.tau_sweep:
        for b in m_ab.blocks: b.attn.mode, b.attn.tau = "absolute", tau
        ev = eval_snn(m_ab, te_l, cfg.snn_time_steps, dev, amp, False, True); t = ev["tok"]
        r = {"tau": tau, "acc": ev["acc"], "ret_pct": t["retention_pct"], "exact_red": t["exact_EA2_attn_red_pct"], "zero_pct": t["zero_pct"]}
        tau_rows.append(r)
        print(f"    tau={tau:.2f} | acc={r['acc']:.2f}% | ret={r['ret_pct']:.2f}% | E[A^2]red={r['exact_red']:.2f}% | A=0={r['zero_pct']:.2f}%", flush=True)
    for md, rt in [("absolute", target_r), ("random", target_r), ("topk", target_r), ("mean", target_r), ("dense", 1.0)]:
        for b in m_ab.blocks: b.attn.mode, b.attn.tau, b.attn.ratio = md, cfg.dsssa_tau, rt
        ev = eval_snn(m_ab, te_l, cfg.snn_time_steps, dev, amp, False, True); t = ev["tok"]
        r = {"mode": md, "acc": ev["acc"], "ret_pct": t["retention_pct"], "exact_red": t["exact_EA2_attn_red_pct"]}
        inf_rows.append(r)
        print(f"    [infer] mode={md:<9} | acc={r['acc']:.2f}% | ret={r['ret_pct']:.2f}% | E[A^2]red={r['exact_red']:.2f}%", flush=True)
    for md in ("random", "topk", "mean"):
        tr_rows.append(train_snn(f"Abl-{md}", SpikingViT(sparse=True, tau=cfg.dsssa_tau, mode=md, ratio=target_r), tr_l, va_l, te_l, cfg.ablation_epochs, 42, cfg.snn_time_steps, cfg.cifar_lr, cfg.cifar_weight_decay, dev, amp))
    abl_out = {"target_ratio": target_r, "tau_sweep": tau_rows, "rule_infer": inf_rows, "rule_trained": tr_rows}
    (OUTPUT_DIR / "ablation_results.json").write_text(json.dumps(abl_out, indent=2, default=str))

    with open(OUTPUT_DIR / "cifar10_ablation_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Exp", "Setting", "Acc%", "Ret%", "ExactEA2Red%"])
        for r in tau_rows: w.writerow(["TauSweep", f"tau={r['tau']}", f"{r['acc']:.2f}", f"{r['ret_pct']:.2f}", f"{r['exact_red']:.2f}"])
        for r in inf_rows: w.writerow(["RuleInfer", r["mode"], f"{r['acc']:.2f}", f"{r['ret_pct']:.2f}", f"{r['exact_red']:.2f}"])
        for r in tr_rows: w.writerow(["RuleTrained", r["label"], f"{r['test_acc']:.2f}", f"{r['tok'].get('retention_pct',0):.2f}", f"{r['tok'].get('exact_EA2_attn_red_pct',0):.2f}"])
    print(f"\n[SAVED] {OUTPUT_DIR / 'cifar10_results.json'}, event_snn_results.json, ablation_results.json", flush=True)


if __name__ == "__main__":
    main()
