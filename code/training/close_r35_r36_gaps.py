"""
close_r35_r36_gaps.py — ZERO-UPLOAD Kaggle / Colab T4 Script to Close R3-5 & R3-6 100%
======================================================================================
No dataset upload needed! Auto-installs spikingjelly and auto-downloads CIFAR-10.
Saves progress after EVERY completed stage (auto-resumes if disconnected).

What this script produces:
  PART 1 — Closes R3-5 (Validation-only tau sweep + latency/power per threshold):
    1. Trains DS-SSA (341,322 params, decay_input=False, tau=0.15, seed=42, 20 ep)
       and saves checkpoint dsssa_341k_s42.pt.
    2. Sweeps tau in [0.05, 0.10, 0.15, 0.25, 0.40, 0.60] strictly on the
       VALIDATION set (va_l, 5,000 images — ZERO test-set leakage!).
    3. Measures TRUE O(A^2) gather/scatter GPU latency (mean +/- within-run SD,
       median, p95, B=1, 100 calls) AND nvidia-smi board power (W, mJ/call) on
       REAL validation images for EVERY SINGLE tau!
    4. Selects best_tau strictly from validation set (highest val_acc with >=10%
       exact E[A^2] reduction, plus reports overall peak val_acc), and evaluates
       it ONCE on the untouched TEST set (te_l, 10,000 images).
    5. Runs same-weights rule ablation (absolute, dense, topk, random, mean)
       strictly on the validation set.

  PART 2 — Closes R3-6 (Extra SNN model size + External ViT token-pruning baselines):
    1. Larger capacity SNN pair (dim=256, L=3, heads=8, decay_input=False, 20 ep):
         - Dense-SpikFormer-Large (~1.72M params)
         - DS-SSA-Large (tau=0.15, IDENTICAL params, 0 overhead!) + latency/power
    2. External conventional-ViT token-pruning baselines (dim=128, L=2, heads=4,
       N=64 patches, exact same 45k/5k/10k CIFAR-10 split, 20 ep, seed=42):
         - ViT-Dense           (baseline)
         - ViT-EViT            (Liang et al., ICLR 2022 — CLS-attn top-k + fuse)
         - ViT-ToMe            (Bolya et al., ICLR 2023 — bipartite token merging)
         - ViT-DynamicViT      (Rao et al., NeurIPS 2021 — MLP gate + extra params!)

Outputs (in /kaggle/working/r35_r36_results or /content/r35_r36_results):
  - r35_r36_master.json
  - r35_tau_val_and_latency.csv
  - r36_scaling_and_pruning_baselines.csv
  - dsssa_341k_s42.pt

How to run on Kaggle (T4 GPU, Internet ON):
  1. Upload ONLY this file (or paste into one notebook cell) and run:
       !python -u close_r35_r36_gaps.py
  2. For a fast 2-min sanity test first:
       !python -u close_r35_r36_gaps.py --quick
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def ensure_pkg(import_name: str, pip_name: Optional[str] = None) -> None:
    try:
        __import__(import_name)
    except ImportError:
        pkg = pip_name or import_name
        print(f"[setup] Installing {pkg} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_pkg("spikingjelly")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from spikingjelly.activation_based import functional, layer, neuron, surrogate


# =============================================================================
# PATHS & DEFAULTS
# =============================================================================
if Path("/kaggle/working").exists():
    WORK_ROOT = Path("/kaggle/working")
elif Path("/content").exists():
    WORK_ROOT = Path("/content")
else:
    WORK_ROOT = Path(".")

OUT_DIR = WORK_ROOT / "r35_r36_results"
DATA_DIR = WORK_ROOT / "cifar10_data"
MASTER_JSON = OUT_DIR / "r35_r36_master.json"
CKPT_341K = OUT_DIR / "dsssa_341k_s42.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
AMP_OK = DEVICE.type == "cuda"
TAU_SWEEP = [0.05, 0.10, 0.15, 0.25, 0.40, 0.60]
SNN_T = 4
BATCH_SIZE = 256
VAL_SIZE = 5000
SEED = 42
ENERGY_MAC_PJ = 4.6  # Horowitz ISSCC 2014 (45 nm CMOS)
ENERGY_AC_PJ = 0.9


def seed_all(s: int = SEED) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def save_master(data: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MASTER_JSON.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


# =============================================================================
# GPU POWER SAMPLER & REAL-IMAGE LATENCY PROFILER
# =============================================================================
class PowerMonitor:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                ).decode().strip().splitlines()
                if out:
                    self.samples.append(float(out[0].strip()))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self) -> None:
        if DEVICE.type == "cuda":
            self._stop.clear()
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def stop(self) -> Dict[str, Any]:
        if self._th is not None:
            self._stop.set()
            self._th.join(timeout=2.0)
        if not self.samples:
            return {"available": False, "n": 0, "mean_w": 0.0, "std_w": 0.0}
        a = np.asarray(self.samples, dtype=np.float64)
        return {
            "available": True,
            "n": int(len(a)),
            "mean_w": float(a.mean()),
            "std_w": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        }


@torch.no_grad()
def profile_latency_and_power(
    model: nn.Module,
    real_imgs: torch.Tensor,
    device: torch.device,
    is_snn: bool,
    runs: int = 100,
    warmup: int = 10,
) -> Dict[str, Any]:
    """
    Times B=1 forward passes on REAL CIFAR-10 validation images (cycled),
    so per-threshold sparse latency reflects TRUE token retention on real images.
    """
    model = model.to(device).eval()
    xs = real_imgs.to(device)
    M = xs.shape[0]
    for i in range(warmup):
        if is_snn:
            model.reset_all()
            for _ in range(SNN_T):
                _ = model(xs[i % M : (i % M) + 1])
        else:
            _ = model(xs[i % M : (i % M) + 1])
    if device.type == "cuda":
        torch.cuda.synchronize()

    pm = PowerMonitor()
    if device.type == "cuda":
        pm.start()
    lats: List[float] = []
    counts_all: List[int] = []
    N_tok = 64
    if is_snn:
        model.set_log(True)
    for i in range(runs):
        inp = xs[i % M : (i % M) + 1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if is_snn:
            model.reset_all()
            for _ in range(SNN_T):
                _ = model(inp)
        else:
            _ = model(inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
    pw = pm.stop() if device.type == "cuda" else {"available": False, "n": 0, "mean_w": 0.0, "std_w": 0.0}
    if is_snn:
        counts_all, N_tok = model.get_log()
        model.set_log(False)

    a = np.asarray(lats, dtype=np.float64)
    mm = float(a.mean())
    out: Dict[str, Any] = {
        "device": str(device),
        "B": 1,
        "runs": int(runs),
        "mean_ms": mm,
        "std_ms_within_run": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "power": pw,
        "board_energy_mJ_per_call": (pw["mean_w"] * mm) if pw.get("available") else None,
    }
    if counts_all:
        out["profiled_mean_A"] = float(np.mean(counts_all))
        out["profiled_ret_pct"] = 100.0 * float(np.mean(counts_all)) / max(1, N_tok)
    return out


# =============================================================================
# DATA LOADERS (EXACT SAME 45k / 5k / 10k SPLIT AS EXISTING PAPER RESULTS)
# =============================================================================
def get_cifar_loaders(seed: int = SEED, batch_size: int = BATCH_SIZE):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    tf_tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_ev = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    full_tr = torchvision.datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=tf_tr)
    full_ev = torchvision.datasets.CIFAR10(str(DATA_DIR), train=True, download=False, transform=tf_ev)
    te_ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=False, download=True, transform=tf_ev)

    g = np.random.default_rng(seed)
    perm = g.permutation(len(full_tr))
    va_idx, tr_idx = perm[:VAL_SIZE].tolist(), perm[VAL_SIZE:].tolist()

    kw = dict(num_workers=2, pin_memory=(DEVICE.type == "cuda"))
    tr_l = DataLoader(Subset(full_tr, tr_idx), batch_size=batch_size, shuffle=True, **kw)
    va_l = DataLoader(Subset(full_ev, va_idx), batch_size=batch_size, shuffle=False, **kw)
    te_l = DataLoader(te_ds, batch_size=batch_size, shuffle=False, **kw)
    return tr_l, va_l, te_l


# =============================================================================
# PART 1 MODELS: EXACT 341,322-PARAM (AND SCALED) SPIKING VIT / DS-SSA
# =============================================================================
def make_atan(alpha: float = 2.0):
    try:
        return surrogate.ATan(alpha=alpha)
    except TypeError:
        return surrogate.ATan()


def make_lif(tau: float = 2.0, v_th: float = 1.0, alpha: float = 2.0):
    sf = make_atan(alpha)
    try:
        return neuron.LIFNode(
            tau=tau, v_threshold=v_th, v_reset=0.0, decay_input=False,
            surrogate_function=sf, detach_reset=True,
        )
    except TypeError:
        return neuron.LIFNode(
            tau=tau, v_threshold=v_th, v_reset=0.0,
            surrogate_function=sf, detach_reset=True,
        )


def exact_spikvit_flops(
    in_ch: int, H: int, W: int, dim: int, num_heads: int, num_blocks: int, num_classes: int, T: int
) -> Dict[str, float]:
    h1, w1 = (H + 1) // 2, (W + 1) // 2
    h2, w2 = (h1 + 1) // 2, (w1 + 1) // 2
    N = h2 * w2
    d_h = dim // num_heads
    stem_macs = in_ch * (dim // 2) * 9 * h1 * w1 + (dim // 2) * dim * 9 * h2 * w2
    proj_macs = 4 * dim * dim * N
    attn_macs = 2 * num_heads * N * N * d_h
    mlp_macs = 2 * dim * (dim * 2) * N
    head_macs = dim * num_classes
    step_macs = stem_macs + num_blocks * (proj_macs + attn_macs + mlp_macs) + head_macs
    return {
        "N": float(N),
        "single_step_macs": float(step_macs),
        "T_total_flops": float(2.0 * T * step_macs),
        "T_dense_attn_flops": float(2.0 * T * num_blocks * attn_macs),
    }


def compute_attention_metrics(counts: List[int], N: int) -> Dict[str, Any]:
    arr = np.asarray(counts, dtype=np.float64)
    if len(arr) == 0 or N <= 0:
        return {}
    nsq = float(N * N)
    ma = float(arr.mean())
    vp = float(arr.var(ddof=0))
    ea2 = float((arr ** 2).mean())
    eid = ma * ma + vp
    nr, er = (ma * ma) / nsq, ea2 / nsq
    zc = int((arr == 0).sum())
    return {
        "n_obs": int(len(arr)),
        "N": int(N),
        "mean_A": ma,
        "std_A_sample": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "var_A_pop": vp,
        "zero_count": zc,
        "zero_pct": 100.0 * zc / len(arr),
        "retention_pct": 100.0 * ma / N,
        "E_A2_exact": ea2,
        "identity_abs_err": abs(ea2 - eid),
        "naive_attn_red_pct": 100.0 * (1.0 - nr),
        "exact_EA2_attn_red_pct": 100.0 * (1.0 - er),
        "overestimation_gap_pp": 100.0 * ((1.0 - nr) - (1.0 - er)),
    }


class DenseSpikingSelfAttention(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4, tau_mem: float = 2.0, v_th: float = 1.0):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.q_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.k_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.v_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.q_lif = make_lif(tau_mem, v_th)
        self.k_lif = make_lif(tau_mem, v_th)
        self.v_lif = make_lif(tau_mem, v_th)
        self.attn_lif = make_lif(tau_mem, v_th)
        self.proj_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.proj_bn = layer.BatchNorm2d(dim)
        self.last_N = 0
        self._log: Optional[List[int]] = None

    def reset_sparse(self) -> None:
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        self.last_N = N
        if self._log is not None:
            self._log.extend([N] * B)
        q = self.q_lif(self.q_conv(x)).reshape(B, self.num_heads, self.head_dim, N)
        k = self.k_lif(self.k_conv(x)).reshape(B, self.num_heads, self.head_dim, N)
        v = self.v_lif(self.v_conv(x)).reshape(B, self.num_heads, self.head_dim, N)
        attn = self.attn_lif((q.transpose(-2, -1) @ k) * (1.0 / math.sqrt(self.head_dim)))
        return self.proj_bn(self.proj_conv((v @ attn.transpose(-2, -1)).reshape(B, C, H, W)))


class GenuineSparseDSSSA(nn.Module):
    def __init__(
        self, dim: int = 128, num_heads: int = 4, tau: float = 0.15,
        mode: str = "absolute", ratio: float = 0.50, tau_mem: float = 2.0, v_th: float = 1.0,
    ):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.tau, self.mode, self.ratio = float(tau), mode, float(ratio)
        self.tau_mem, self.v_th = float(tau_mem), float(v_th)
        self.sf = make_atan(2.0)

        self.q_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.k_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.v_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.q_lif = make_lif(tau_mem, v_th)
        self.k_lif = make_lif(tau_mem, v_th)
        self.v_lif = make_lif(tau_mem, v_th)
        self.attn_lif = make_lif(tau_mem, v_th)
        self.proj_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.proj_bn = layer.BatchNorm2d(dim)

        self.use_gather_exec = False
        self._qv: Dict[int, torch.Tensor] = {}
        self._kv: Dict[int, torch.Tensor] = {}
        self._vv: Dict[int, torch.Tensor] = {}
        self._av: Dict[int, torch.Tensor] = {}
        self.last_N = 0
        self._sr: List[float] = []
        self._log: Optional[List[int]] = None

    def reset_sparse(self) -> None:
        self._qv.clear(); self._kv.clear(); self._vv.clear(); self._av.clear()
        self._sr.clear()

    def _select_mask(self, act: torch.Tensor) -> torch.Tensor:
        B, N = act.shape
        if self.mode == "dense":
            return torch.ones((B, N), dtype=torch.bool, device=act.device)
        if self.mode == "absolute":
            return act > self.tau
        if self.mode == "mean":
            return act > act.mean(dim=1, keepdim=True)
        k = max(0, min(N, int(round(self.ratio * N))))
        m = torch.zeros((B, N), dtype=torch.bool, device=act.device)
        if k > 0:
            if self.mode == "topk":
                m.scatter_(1, torch.topk(act, k, dim=1)[1], True)
            elif self.mode == "random":
                for b in range(B):
                    m[b, torch.randperm(N, device=act.device)[:k]] = True
        return m

    def _lif1d(self, inp: torch.Tensor, sd: Dict[int, torch.Tensor], b: int, idx: torch.Tensor) -> torch.Tensor:
        dec = 1.0 - 1.0 / self.tau_mem
        C = inp.shape[1]
        vf = sd.get(b)
        if vf is not None and vf.shape == (self.last_N, C) and vf.device == inp.device:
            vf = vf * dec
            vs = vf[idx, :] + inp
        else:
            vf = torch.zeros((self.last_N, C), dtype=inp.dtype, device=inp.device)
            vs = inp
        sp = self.sf(vs - self.v_th)
        nf = vf.detach().clone()
        nf[idx, :] = (vs * (1.0 - sp.detach())).detach()
        sd[b] = nf
        return sp

    def _lif_att(self, inp: torch.Tensor, b: int, idx: torch.Tensor) -> torch.Tensor:
        dec = 1.0 - 1.0 / self.tau_mem
        H = inp.shape[0]
        vf = self._av.get(b)
        if vf is not None and vf.shape == (H, self.last_N, self.last_N) and vf.device == inp.device:
            vf = vf * dec
            vs = vf[:, idx, :][:, :, idx] + inp
        else:
            vf = torch.zeros((H, self.last_N, self.last_N), dtype=inp.dtype, device=inp.device)
            vs = inp
        sp = self.sf(vs - self.v_th)
        nf = vf.detach().clone()
        nf[:, idx[:, None], idx[None, :]] = (vs * (1.0 - sp.detach())).detach()
        self._av[b] = nf
        return sp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, C, H, W = xf.shape
            N = H * W
            self.last_N = N
            x_flat = xf.flatten(2).transpose(1, 2)
            act = x_flat.clamp(0.0, 1.0).mean(dim=-1)
            mask = self._select_mask(act)
            self._sr.append(float(act.detach().mean().item()))
            sc = 1.0 / math.sqrt(self.head_dim)
            dec = 1.0 - 1.0 / self.tau_mem

            if self.mode == "dense":
                if self._log is not None:
                    self._log.extend([N] * B)
                q = self.q_lif(self.q_conv(xf)).reshape(B, self.num_heads, self.head_dim, N)
                k = self.k_lif(self.k_conv(xf)).reshape(B, self.num_heads, self.head_dim, N)
                v = self.v_lif(self.v_conv(xf)).reshape(B, self.num_heads, self.head_dim, N)
                asp = self.attn_lif((q.transpose(-2, -1) @ k) * sc)
                return self.proj_bn(self.proj_conv((v @ asp.transpose(-2, -1)).reshape(B, C, H, W)))

            if not self.use_gather_exec:
                counts_t = mask.sum(dim=1)
                if self._log is not None:
                    self._log.extend(counts_t.detach().cpu().tolist())
                m_img = mask.reshape(B, 1, H, W).to(xf.dtype)
                xm = xf * m_img
                q = self.q_lif(self.q_conv(xm) * m_img).reshape(B, self.num_heads, self.head_dim, N)
                k = self.k_lif(self.k_conv(xm) * m_img).reshape(B, self.num_heads, self.head_dim, N)
                v = self.v_lif(self.v_conv(xm) * m_img).reshape(B, self.num_heads, self.head_dim, N)
                m_pair = (mask.unsqueeze(2) & mask.unsqueeze(1)).unsqueeze(1).to(xf.dtype)
                asp = self.attn_lif((q.transpose(-2, -1) @ k) * sc * m_pair) * m_pair
                ctx = (v @ asp.transpose(-2, -1)).reshape(B, C, H, W) * m_img
                z_any = (counts_t > 0).reshape(B, 1, 1, 1).to(xf.dtype)
                return self.proj_bn(self.proj_conv(ctx)) * z_any

            out = torch.zeros_like(x_flat)
            zmask = torch.ones((B, 1, 1, 1), dtype=xf.dtype, device=xf.device)
            counts: List[int] = []
            for b in range(B):
                idx = torch.nonzero(mask[b], as_tuple=True)[0]
                A = int(idx.numel())
                counts.append(A)
                if A == 0:
                    zmask[b] = 0.0
                    for d in (self._qv, self._kv, self._vv, self._av):
                        if b in d:
                            d[b] = d[b] * dec
                    continue
                xa = x_flat[b, idx, :].transpose(0, 1).contiguous().view(1, C, A, 1)
                q = self._lif1d(self.q_conv(xa).view(C, A).transpose(0, 1), self._qv, b, idx)
                k = self._lif1d(self.k_conv(xa).view(C, A).transpose(0, 1), self._kv, b, idx)
                v = self._lif1d(self.v_conv(xa).view(C, A).transpose(0, 1), self._vv, b, idx)
                qh = q.view(A, self.num_heads, self.head_dim).permute(1, 0, 2)
                kh = k.view(A, self.num_heads, self.head_dim).permute(1, 0, 2)
                vh = v.view(A, self.num_heads, self.head_dim).permute(1, 0, 2)
                asp = self._lif_att((qh @ kh.transpose(-2, -1)) * sc, b, idx)
                out[b, idx, :] = (asp @ vh).permute(1, 0, 2).contiguous().view(A, C)
            if self._log is not None:
                self._log.extend(counts)
            return self.proj_bn(self.proj_conv(out.transpose(1, 2).reshape(B, C, H, W))) * zmask


class SpikingBlock(nn.Module):
    def __init__(self, attn: nn.Module, dim: int = 128, tau_mem: float = 2.0, v_th: float = 1.0):
        super().__init__()
        self.attn = attn
        self.mlp_conv1 = layer.Conv2d(dim, dim * 2, 1, bias=False)
        self.mlp_bn1 = layer.BatchNorm2d(dim * 2)
        self.mlp_lif1 = make_lif(tau_mem, v_th)
        self.mlp_conv2 = layer.Conv2d(dim * 2, dim, 1, bias=False)
        self.mlp_bn2 = layer.BatchNorm2d(dim)
        self.mlp_lif2 = make_lif(tau_mem, v_th)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        m = self.mlp_lif1(self.mlp_bn1(self.mlp_conv1(x)))
        m = self.mlp_lif2(self.mlp_bn2(self.mlp_conv2(m)))
        return x + m


class SpikingViT(nn.Module):
    def __init__(
        self, dim: int = 128, num_blocks: int = 2, num_heads: int = 4,
        sparse: bool = False, tau: float = 0.15, mode: str = "absolute", ratio: float = 0.80,
    ):
        super().__init__()
        self.patch_embed = nn.Sequential(
            layer.Conv2d(3, dim // 2, 3, stride=2, padding=1, bias=False),
            layer.BatchNorm2d(dim // 2),
            make_lif(2.0, 1.0),
            layer.Conv2d(dim // 2, dim, 3, stride=2, padding=1, bias=False),
            layer.BatchNorm2d(dim),
            make_lif(2.0, 1.0),
        )
        self.blocks = nn.ModuleList([
            SpikingBlock(
                GenuineSparseDSSSA(dim, num_heads, tau, mode, ratio) if sparse else DenseSpikingSelfAttention(dim, num_heads),
                dim, 2.0, 1.0,
            )
            for _ in range(num_blocks)
        ])
        self.pool = layer.AdaptiveAvgPool2d((1, 1))
        self.head = layer.Linear(dim, 10)

    def reset_all(self) -> None:
        functional.reset_net(self)
        for b in self.blocks:
            b.attn.reset_sparse()

    def set_log(self, on: bool) -> None:
        for b in self.blocks:
            b.attn._log = [] if on else None

    def set_gather_exec(self, on: bool) -> None:
        for b in self.blocks:
            if hasattr(b.attn, "use_gather_exec"):
                b.attn.use_gather_exec = bool(on)

    def get_log(self) -> Tuple[List[int], int]:
        cs: List[int] = []
        N = 64
        for b in self.blocks:
            N = b.attn.last_N or N
            if b.attn._log:
                cs.extend(b.attn._log)
        return cs, N

    def spike_rate(self) -> float:
        sr = [float(np.mean(b.attn._sr)) for b in self.blocks if getattr(b.attn, "_sr", None)]
        return float(np.mean(sr)) if sr else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for b in self.blocks:
            x = b(x)
        return self.head(torch.flatten(self.pool(x), 1))


# =============================================================================
# PART 2 MODELS: EXTERNAL CONVENTIONAL-ViT TOKEN-PRUNING BASELINES (R3-6)
# =============================================================================
class ViTBlock(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hd = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, dim))

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        if return_attn:
            return x, attn, k.mean(dim=1)
        return x


def tome_merge(x: torch.Tensor, metric: torch.Tensor, r: int) -> torch.Tensor:
    """
    ToMe-style bipartite soft matching (Bolya et al., ICLR 2023).
    Never merges CLS token at index 0.
    """
    B, N, C = x.shape
    if r <= 0 or N <= 4:
        return x
    cls_tok, pat = x[:, :1, :], x[:, 1:, :]
    mp = metric[:, 1:, :]
    mp = mp / (mp.norm(dim=-1, keepdim=True) + 1e-6)
    a, b = mp[:, 0::2, :], mp[:, 1::2, :]  # even / odd
    xa, xb = pat[:, 0::2, :], pat[:, 1::2, :]
    r = min(r, a.shape[1], b.shape[1])
    if r <= 0:
        return x
    scores = a @ b.transpose(-1, -2)       # [B, na, nb]
    node_max, node_idx = scores.max(dim=-1)  # best match in B for each A
    edge_order = node_max.argsort(dim=-1, descending=True)
    src_merge = edge_order[:, :r]          # indices in A to merge
    src_keep = edge_order[:, r:]           # indices in A kept unmerged

    # Gather kept A tokens
    a_keep = torch.gather(xa, 1, src_keep.unsqueeze(-1).expand(-1, -1, C))
    # Average merged A tokens into their target B tokens
    dst_idx = torch.gather(node_idx, 1, src_merge)  # [B, r]
    a_merge = torch.gather(xa, 1, src_merge.unsqueeze(-1).expand(-1, -1, C))
    b_sum = xb.clone()
    b_cnt = torch.ones((B, xb.shape[1], 1), device=x.device, dtype=x.dtype)
    b_sum.scatter_add_(1, dst_idx.unsqueeze(-1).expand(-1, -1, C), a_merge)
    b_cnt.scatter_add_(1, dst_idx.unsqueeze(-1), torch.ones((B, r, 1), device=x.device, dtype=x.dtype))
    b_merged = b_sum / b_cnt
    return torch.cat([cls_tok, a_keep, b_merged], dim=1)


class BaselineViTPruning(nn.Module):
    """
    Unified 64-token ViT (dim=128, L=2, heads=4) supporting:
      - 'dense'      : standard ViT baseline
      - 'evit'       : EViT-style CLS-attn top-k + 1 fused inattentive token (ICLR 2022)
      - 'tome'       : ToMe-style bipartite token merging (ICLR 2023)
      - 'dynamicvit' : DynamicViT-style learned MLP gating module (NeurIPS 2021)
    """
    def __init__(self, method: str = "dense", dim: int = 128, depth: int = 2, heads: int = 4, keep_ratio: float = 0.80):
        super().__init__()
        self.method = method
        self.keep_ratio = keep_ratio
        self.N = 64
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([ViTBlock(dim, heads, 2.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)
        self.extra_gate_params = 0
        if method == "dynamicvit":
            self.gate = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
            self.extra_gate_params = count_params(self.gate)
        self.last_tokens_b2 = 64
        self.aux_ratio_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        p = self.patch(x).flatten(2).transpose(1, 2)  # [B, 64, C]
        tok = torch.cat([self.cls_token.expand(B, -1, -1), p], dim=1) + self.pos_embed
        self.aux_ratio_loss = None

        if self.method == "dense":
            for blk in self.blocks:
                tok = blk(tok)
            self.last_tokens_b2 = 64
        elif self.method == "evit":
            tok, attn, _ = self.blocks[0](tok, return_attn=True)
            # Mean CLS->patch attention across heads
            cls_attn = attn[:, :, 0, 1:].mean(dim=1)  # [B, 64]
            k = max(1, int(round(self.keep_ratio * 64)))
            _, idx = torch.sort(cls_attn, dim=-1, descending=True)
            keep_idx, drop_idx = idx[:, :k], idx[:, k:]
            pat = tok[:, 1:, :]
            kept = torch.gather(pat, 1, keep_idx.unsqueeze(-1).expand(-1, -1, tok.shape[-1]))
            if drop_idx.shape[1] > 0:
                dropped = torch.gather(pat, 1, drop_idx.unsqueeze(-1).expand(-1, -1, tok.shape[-1]))
                w = torch.gather(cls_attn, 1, drop_idx).unsqueeze(-1)
                fused = (dropped * w).sum(dim=1, keepdim=True) / (w.sum(dim=1, keepdim=True) + 1e-6)
                tok = torch.cat([tok[:, :1, :], kept, fused], dim=1)
                self.last_tokens_b2 = k + 1
            else:
                tok = torch.cat([tok[:, :1, :], kept], dim=1)
                self.last_tokens_b2 = k
            tok = self.blocks[1](tok)
        elif self.method == "tome":
            tok, _, met = self.blocks[0](tok, return_attn=True)
            r_drop = max(1, int(round((1.0 - self.keep_ratio) * 64)))
            tok = tome_merge(tok, met, r=r_drop)
            self.last_tokens_b2 = tok.shape[1] - 1
            tok = self.blocks[1](tok)
        elif self.method == "dynamicvit":
            tok = self.blocks[0](tok)
            pat = tok[:, 1:, :]
            prob = torch.sigmoid(self.gate(pat).squeeze(-1))  # [B, 64]
            if self.training:
                hard = (prob >= 0.5).to(prob.dtype)
                mask = hard - prob.detach() + prob  # straight-through
                self.aux_ratio_loss = (prob.mean() - self.keep_ratio) ** 2
                tok = torch.cat([tok[:, :1, :], pat * mask.unsqueeze(-1)], dim=1)
                self.last_tokens_b2 = int(round(prob.detach().sum(dim=1).mean().item()))
                tok = self.blocks[1](tok)
            else:
                # True token gathering at inference!
                k = max(1, int(round(prob.mean(dim=0).ge(0.5).sum().item()))) if B == 1 else max(1, int(round(self.keep_ratio * 64)))
                if B == 1:
                    idx = torch.nonzero(prob[0] >= 0.5, as_tuple=True)[0]
                    if idx.numel() == 0:
                        tok = tok[:, :1, :]
                        self.last_tokens_b2 = 0
                    else:
                        tok = torch.cat([tok[:, :1, :], pat[:, idx, :]], dim=1)
                        self.last_tokens_b2 = int(idx.numel())
                else:
                    _, idx = torch.topk(prob, k, dim=-1)
                    kept = torch.gather(pat, 1, idx.unsqueeze(-1).expand(-1, -1, pat.shape[-1]))
                    tok = torch.cat([tok[:, :1, :], kept], dim=1)
                    self.last_tokens_b2 = k
                tok = self.blocks[1](tok)
        else:
            raise ValueError(self.method)

        return self.head(self.norm(tok[:, 0]))


# =============================================================================
# TRAIN & EVAL HELPERS
# =============================================================================
@torch.no_grad()
def eval_snn(model: SpikingViT, loader: DataLoader, collect_tokens: bool = True) -> Dict[str, Any]:
    model.eval()
    if collect_tokens:
        model.set_log(True)
    ok = tot = 0
    srs: List[float] = []
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        model.reset_all()
        with torch.amp.autocast("cuda", enabled=AMP_OK):
            ls = sum(model(x) for _ in range(SNN_T)) / float(SNN_T)
        ok += int((ls.argmax(1) == y).sum().item())
        tot += int(y.size(0))
        srs.append(model.spike_rate())
    tok, N = {}, 64
    if collect_tokens:
        cs, N = model.get_log()
        model.set_log(False)
        tok = compute_attention_metrics(cs, N)
    return {"acc": 100.0 * ok / max(1, tot), "tok": tok, "spike_rate": float(np.mean(srs)) if srs else 0.0}


def train_snn(label: str, model: SpikingViT, tr_l, va_l, te_l, epochs: int) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    seed_all(SEED)
    model = model.to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_OK)
    bv, be, bs = -1.0, 0, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        lsum = n = 0
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            model.reset_all()
            with torch.amp.autocast("cuda", enabled=AMP_OK):
                lo = sum(model(x) for _ in range(SNN_T)) / float(SNN_T)
                loss = F.cross_entropy(lo, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lsum += float(loss.item()) * y.size(0)
            n += int(y.size(0))
        sch.step()
        va = eval_snn(model, va_l, False)["acc"]
        if va > bv:
            bv, be = va, ep
            bs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs) or ep % 5 == 0:
            print(f"  [{label}] Ep {ep:02d}/{epochs:02d} | loss={lsum/max(1,n):.4f} | val={va:.2f}% (best={bv:.2f}%) | {time.perf_counter()-te:.1f}s", flush=True)
    if bs:
        model.load_state_dict({k: v.to(DEVICE) for k, v in bs.items()})
    ev_te = eval_snn(model, te_l, True)
    res = {
        "label": label,
        "params": count_params(model),
        "epochs": epochs,
        "best_val": bv,
        "best_ep": be,
        "test_acc": ev_te["acc"],
        "tok": ev_te["tok"],
        "spike_rate": ev_te["spike_rate"],
        "train_s": time.perf_counter() - t0,
    }
    print(f"==> [{label}] params={res['params']:,} | val={bv:.2f}%(@ep{be}) | TEST={ev_te['acc']:.2f}% | ret={ev_te['tok'].get('retention_pct',0):.2f}% | E[A^2]red={ev_te['tok'].get('exact_EA2_attn_red_pct',0):.2f}% | {res['train_s']:.1f}s", flush=True)
    return res, bs


@torch.no_grad()
def eval_vit(model: BaselineViTPruning, loader: DataLoader) -> Dict[str, Any]:
    model.eval()
    ok = tot = 0
    cnts: List[int] = []
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=AMP_OK):
            lo = model(x)
        ok += int((lo.argmax(1) == y).sum().item())
        tot += int(y.size(0))
        cnts.extend([model.last_tokens_b2] * int(y.size(0)))
    tok = compute_attention_metrics(cnts, 64)
    return {"acc": 100.0 * ok / max(1, tot), "tok": tok}


def train_vit(label: str, model: BaselineViTPruning, tr_l, va_l, te_l, epochs: int, real_val_imgs: torch.Tensor, prof_runs: int) -> Dict[str, Any]:
    seed_all(SEED)
    model = model.to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_OK)
    bv, be, bs = -1.0, 0, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        lsum = n = 0
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=AMP_OK):
                lo = model(x)
                loss = F.cross_entropy(lo, y)
                if model.aux_ratio_loss is not None:
                    loss = loss + 2.0 * model.aux_ratio_loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lsum += float(loss.item()) * y.size(0)
            n += int(y.size(0))
        sch.step()
        va = eval_vit(model, va_l)["acc"]
        if va > bv:
            bv, be = va, ep
            bs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs) or ep % 5 == 0:
            print(f"  [{label}] Ep {ep:02d}/{epochs:02d} | loss={lsum/max(1,n):.4f} | val={va:.2f}% (best={bv:.2f}%) | {time.perf_counter()-te:.1f}s", flush=True)
    if bs:
        model.load_state_dict({k: v.to(DEVICE) for k, v in bs.items()})
    ev_te = eval_vit(model, te_l)
    lat = profile_latency_and_power(model, real_val_imgs, DEVICE, is_snn=False, runs=prof_runs)
    res = {
        "label": label,
        "params": count_params(model),
        "extra_gate_params": model.extra_gate_params,
        "epochs": epochs,
        "best_val": bv,
        "best_ep": be,
        "test_acc": ev_te["acc"],
        "ret_b2_pct": ev_te["tok"].get("retention_pct", 100.0),
        "exact_EA2_red_b2_pct": ev_te["tok"].get("exact_EA2_attn_red_pct", 0.0),
        "lat_b1": lat,
        "train_s": time.perf_counter() - t0,
    }
    print(f"==> [{label}] params={res['params']:,} (gate={res['extra_gate_params']:,}) | TEST={res['test_acc']:.2f}% | ret_B2={res['ret_b2_pct']:.1f}% | lat={lat['mean_ms']:.2f}ms | W={lat['power']['mean_w']:.2f} | {res['train_s']:.1f}s", flush=True)
    return res


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1-epoch smoke test")
    args, _ = ap.parse_known_args()

    epochs = 1 if args.quick else 20
    prof_runs = 15 if args.quick else 100
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== R3-5 & R3-6 GAP CLOSER | {DEVICE} ({GPU_NAME}) | AMP={AMP_OK} | epochs={epochs} ===", flush=True)

    M: Dict[str, Any] = {}
    if MASTER_JSON.exists() and not args.quick:
        M = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
        print(f"[resume] Loaded existing progress from {MASTER_JSON}", flush=True)

    tr_l, va_l, te_l = get_cifar_loaders(SEED, BATCH_SIZE)
    # Grab 100 REAL validation images for honest per-tau latency profiling
    real_val_imgs = next(iter(va_l))[0][:100].contiguous()

    # -------------------------------------------------------------------------
    # PART 1: R3-5 — VALIDATION-ONLY TAU SWEEP + PER-TAU TRUE GATHER LATENCY
    # -------------------------------------------------------------------------
    print("\n======================================================================")
    print("PART 1 (R3-5): VALIDATION-ONLY TAU SWEEP & PER-THRESHOLD LATENCY/POWER")
    print("======================================================================")
    if "r35" not in M or not CKPT_341K.exists():
        m341 = SpikingViT(dim=128, num_blocks=2, num_heads=4, sparse=True, tau=0.15)
        r341, sd341 = train_snn("DS-SSA-341K", m341, tr_l, va_l, te_l, epochs)
        torch.save(sd341, CKPT_341K)
        print(f"[saved checkpoint] {CKPT_341K}", flush=True)

        m_sw = SpikingViT(dim=128, num_blocks=2, num_heads=4, sparse=True, tau=0.15).to(DEVICE)
        m_sw.load_state_dict({k: v.to(DEVICE) for k, v in sd341.items()})

        tau_rows = []
        for tau in TAU_SWEEP:
            for b in m_sw.blocks:
                b.attn.mode, b.attn.tau = "absolute", tau
            m_sw.set_gather_exec(False)
            ev_v = eval_snn(m_sw, va_l, True)
            tv = ev_v["tok"]
            # Real O(A^2) gather/scatter latency on real validation images!
            m_sw.set_gather_exec(True)
            lat = profile_latency_and_power(m_sw, real_val_imgs, DEVICE, is_snn=True, runs=prof_runs)
            m_sw.set_gather_exec(False)
            row = {
                "tau": tau,
                "val_acc": ev_v["acc"],
                "ret_pct": tv["retention_pct"],
                "naive_red_pct": tv["naive_attn_red_pct"],
                "exact_EA2_red_pct": tv["exact_EA2_attn_red_pct"],
                "zero_pct": tv["zero_pct"],
                "gather_mean_ms": lat["mean_ms"],
                "gather_std_ms": lat["std_ms_within_run"],
                "gather_med_ms": lat["median_ms"],
                "gather_p95_ms": lat["p95_ms"],
                "power_w": lat["power"]["mean_w"],
                "board_energy_mJ": lat["board_energy_mJ_per_call"],
                "profiled_mean_A": lat.get("profiled_mean_A"),
            }
            tau_rows.append(row)
            print(
                f"  tau={tau:.2f} | VAL={row['val_acc']:.2f}% | ret={row['ret_pct']:.2f}% | "
                f"E[A^2]red={row['exact_EA2_red_pct']:.2f}% | A=0={row['zero_pct']:.2f}% | "
                f"gather_B1={row['gather_mean_ms']:.2f}+/-{row['gather_std_ms']:.2f}ms | "
                f"W={row['power_w']:.2f} | mJ={row['board_energy_mJ'] or 0:.1f}",
                flush=True,
            )

        # Pick best tau strictly from validation set!
        peak_row = max(tau_rows, key=lambda r: r["val_acc"])
        eff_cands = [r for r in tau_rows if r["exact_EA2_red_pct"] >= 10.0]
        chosen = max(eff_cands, key=lambda r: r["val_acc"]) if eff_cands else peak_row
        # Final UNTOUCHED test evaluation ONLY at validation-selected tau
        for b in m_sw.blocks:
            b.attn.mode, b.attn.tau = "absolute", chosen["tau"]
        m_sw.set_gather_exec(False)
        ev_final_te = eval_snn(m_sw, te_l, True)
        print(f"  --> Val-selected tau={chosen['tau']:.2f} (val={chosen['val_acc']:.2f}%) | FINAL TEST={ev_final_te['acc']:.2f}% (E[A^2]red={ev_final_te['tok']['exact_EA2_attn_red_pct']:.2f}%)", flush=True)

        # Validation-only same-weights rule ablation (NO test leakage!)
        target_r = max(0.05, min(0.95, chosen["ret_pct"] / 100.0))
        rule_val = []
        for md in ("absolute", "dense", "topk", "random", "mean"):
            for b in m_sw.blocks:
                b.attn.mode, b.attn.tau, b.attn.ratio = md, chosen["tau"], target_r
            ev_r = eval_snn(m_sw, va_l, True)
            tr = ev_r["tok"]
            rule_val.append({
                "mode": md, "val_acc": ev_r["acc"],
                "ret_pct": tr["retention_pct"], "exact_EA2_red_pct": tr["exact_EA2_attn_red_pct"],
            })
            print(f"  [val rule] {md:<9} | VAL={ev_r['acc']:.2f}% | ret={tr['retention_pct']:.2f}% | E[A^2]red={tr['exact_EA2_attn_red_pct']:.2f}%", flush=True)

        M["r35"] = {
            "base_341k": r341,
            "tau_sweep_val_and_latency": tau_rows,
            "val_peak_tau": peak_row["tau"],
            "val_selected_tau": chosen["tau"],
            "final_test_at_val_selected_tau": ev_final_te,
            "rule_ablation_val_only": rule_val,
        }
        save_master(M)

        with open(OUT_DIR / "r35_tau_val_and_latency.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tau", "ValAcc%", "Ret%", "NaiveRed%", "ExactEA2Red%", "A0%", "GatherMean_ms", "GatherSD_ms", "Med_ms", "P95_ms", "Power_W", "BoardE_mJ"])
            for r in tau_rows:
                w.writerow([r["tau"], f"{r['val_acc']:.2f}", f"{r['ret_pct']:.2f}", f"{r['naive_red_pct']:.2f}", f"{r['exact_EA2_red_pct']:.2f}", f"{r['zero_pct']:.2f}", f"{r['gather_mean_ms']:.2f}", f"{r['gather_std_ms']:.2f}", f"{r['gather_med_ms']:.2f}", f"{r['gather_p95_ms']:.2f}", f"{r['power_w']:.2f}", f"{(r['board_energy_mJ'] or 0):.1f}"])
    else:
        print("  [skip] PART 1 already saved.", flush=True)

    # -------------------------------------------------------------------------
    # PART 2A: R3-6 — LARGER CAPACITY SNN PAIR (dim=256, L=3, heads=8)
    # -------------------------------------------------------------------------
    print("\n======================================================================")
    print("PART 2A (R3-6): LARGER SNN CAPACITY (dim=256, L=3, heads=8)")
    print("======================================================================")
    M.setdefault("r36_large_snn", {})
    if "dense_large" not in M["r36_large_snn"]:
        md = SpikingViT(dim=256, num_blocks=3, num_heads=8, sparse=False)
        rd, sdd = train_snn("Dense-SpikFormer-Large", md, tr_l, va_l, te_l, epochs)
        md.load_state_dict({k: v.to(DEVICE) for k, v in sdd.items()})
        rd["lat_b1"] = profile_latency_and_power(md, real_val_imgs, DEVICE, is_snn=True, runs=prof_runs)
        rd["exact_flops"] = exact_spikvit_flops(3, 32, 32, 256, 8, 3, 10, SNN_T)
        M["r36_large_snn"]["dense_large"] = rd
        save_master(M)

    if "dsssa_large" not in M["r36_large_snn"]:
        ms = SpikingViT(dim=256, num_blocks=3, num_heads=8, sparse=True, tau=0.15)
        rs, sds = train_snn("DS-SSA-Large", ms, tr_l, va_l, te_l, epochs)
        ms.load_state_dict({k: v.to(DEVICE) for k, v in sds.items()})
        ms.set_gather_exec(True)
        rs["lat_gather_b1"] = profile_latency_and_power(ms, real_val_imgs, DEVICE, is_snn=True, runs=prof_runs)
        ms.set_gather_exec(False)
        M["r36_large_snn"]["dsssa_large"] = rs
        save_master(M)

    # -------------------------------------------------------------------------
    # PART 2B: R3-6 — EXTERNAL ViT TOKEN-PRUNING BASELINES (SAME SPLIT!)
    # -------------------------------------------------------------------------
    print("\n======================================================================")
    print("PART 2B (R3-6): EXTERNAL ViT TOKEN-PRUNING BASELINES (EViT/ToMe/DynViT)")
    print("======================================================================")
    M.setdefault("r36_vit_baselines", {})
    for meth, lbl in [
        ("dense", "ViT-Dense"),
        ("evit", "ViT-EViT"),
        ("tome", "ViT-ToMe"),
        ("dynamicvit", "ViT-DynamicViT"),
    ]:
        if meth not in M["r36_vit_baselines"]:
            mv = BaselineViTPruning(method=meth, dim=128, depth=2, heads=4, keep_ratio=0.80)
            M["r36_vit_baselines"][meth] = train_vit(lbl, mv, tr_l, va_l, te_l, epochs, real_val_imgs, prof_runs)
            save_master(M)

    # Write clean summary CSV for R3-6
    with open(OUT_DIR / "r36_scaling_and_pruning_baselines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Params", "ExtraGateParams", "BestVal%", "TestAcc%", "Ret%", "ExactEA2Red%", "LatB1_ms", "Power_W", "BoardE_mJ"])
        for k, r in M["r36_large_snn"].items():
            lt = r.get("lat_b1") or r.get("lat_gather_b1") or {}
            w.writerow([r["label"], r["params"], 0, f"{r['best_val']:.2f}", f"{r['test_acc']:.2f}", f"{r['tok'].get('retention_pct',100):.2f}", f"{r['tok'].get('exact_EA2_attn_red_pct',0):.2f}", f"{lt.get('mean_ms',0):.2f}", f"{lt.get('power',{}).get('mean_w',0):.2f}", f"{(lt.get('board_energy_mJ_per_call') or 0):.1f}"])
        for k, r in M["r36_vit_baselines"].items():
            lt = r["lat_b1"]
            w.writerow([r["label"], r["params"], r["extra_gate_params"], f"{r['best_val']:.2f}", f"{r['test_acc']:.2f}", f"{r['ret_b2_pct']:.2f}", f"{r['exact_EA2_red_b2_pct']:.2f}", f"{lt['mean_ms']:.2f}", f"{lt['power']['mean_w']:.2f}", f"{(lt['board_energy_mJ_per_call'] or 0):.1f}"])

    print(f"\n[ALL DONE!] Saved results in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
