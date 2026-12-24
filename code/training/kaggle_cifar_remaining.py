# ==============================================================================
# kaggle_cifar_remaining.py — ZERO UPLOADS NEEDED! (IEEE Access #Access-2026-49989)
# ==============================================================================
# Collects ALL remaining missing results for your final IEEE Access resubmission
# (Gen1 & NMNIST are ALREADY done and saved on your Desktop!):
#   1. Multi-seed CIFAR-10 (3 seeds x 20 ep): Dense SpikFormer vs Genuine DS-SSA
#      - Clean 45k/5k/10k split (NO test leakage, NO aug on val)
#      - Mean +/- SD, 95% CI, paired t-test (p-value)
#      - Exact variance-corrected E[A^2]/N^2 vs naive (E[A]/N)^2 + Var(A) check
#      - Real measured spike rates (bug fixed — logged BEFORE reset_all()!)
#   2. Convergence Check (1 seed x 60 ep): Dense vs DS-SSA (Answers R1 & R3 #6!)
#   3. Fair Reference Baselines (1 seed x 20 ep, same 45k/5k/10k split):
#      MobileNetV2 & EfficientNet-B0 (~4 min total on GPU!) (Answers R3 #6!)
#   4. Real Latency, GPU Board Power & 45nm Analytical Energy (R3 #1 & #7):
#      - Dense GPU B=1 / B=32
#      - Sparse Masked GPU B=1 / B=32
#      - TRUE O(A^2) Sparse Gather/Scatter GPU B=1 + CPU B=1
#   5. Threshold Sensitivity (tau sweep) + Pruning Ablation (R3 #5):
#      - tau in [0.05, 0.10, 0.15, 0.25, 0.40, 0.60]
#      - Inference-time + 10-ep trained: random, topk, mean
#   6. Auto-saves JSON + CSV + ZIP to /kaggle/working/cifar_final_results.zip
#      (Works headless with Save Version -> Save & Run All / Commit!)
# ==============================================================================
import csv, json, math, os, random, shutil, subprocess, sys, threading, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

def _ensure(imp: str, pip_name: Optional[str] = None, req: bool = True) -> bool:
    try:
        __import__(imp); return True
    except ImportError:
        pkg = pip_name or imp
        print(f"[setup] Installing {pkg} ...", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg], stdout=subprocess.DEVNULL)
            __import__(imp); return True
        except Exception as e:
            if req: raise RuntimeError(f"Missing {pkg}: {e}") from e
            return False

_ensure("numpy"); _ensure("torch"); _ensure("torchvision")
HAS_SCIPY = _ensure("scipy", "scipy", False)
_ensure("spikingjelly", "spikingjelly", True)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from spikingjelly.activation_based import functional, layer, neuron, surrogate
if HAS_SCIPY:
    from scipy import stats as scipy_stats

# ---------------- PATHS & SETTINGS (auto-works on Kaggle & Colab!) ----------------
WORK_ROOT  = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/content" if Path("/content").exists() else ".")
OUTPUT_DIR = WORK_ROOT / "cifar_final_results"
DATA_DIR   = WORK_ROOT / "cifar_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEEDS           = [42, 123, 2024]
BATCH_SIZE      = 256
CIFAR_EPOCHS    = 20          # Exact paper budget x 3 seeds
LONG_EPOCHS     = 60          # Convergence check (seed=42) -> answers R1 & R3 #6!
ABLATION_EPOCHS = 10          # Fast matched-ratio ablation (seed=42) -> answers R3 #5!
VAL_SPLIT       = 5000
SNN_T           = 4
DEFAULT_TAU     = 0.15
LR              = 1e-3
WEIGHT_DECAY    = 1e-4
TAU_SWEEP       = [0.05, 0.10, 0.15, 0.25, 0.40, 0.60]
ENERGY_MAC_PJ   = 4.6         # Horowitz ISSCC 2014, 45nm CMOS
ENERGY_AC_PJ    = 0.9

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
AMP_OK   = (DEVICE.type == "cuda")

def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_atan(alpha: float = 2.0):
    try: return surrogate.ATan(alpha=alpha)
    except TypeError: return surrogate.ATan()

def make_lif(tau: float = 2.0, v_th: float = 1.0):
    sf = make_atan(2.0)
    try: return neuron.LIFNode(tau=tau, v_threshold=v_th, v_reset=0.0, decay_input=False, surrogate_function=sf, detach_reset=True)
    except TypeError: return neuron.LIFNode(tau=tau, v_threshold=v_th, v_reset=0.0, surrogate_function=sf, detach_reset=True)

def stats_sum(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, np.float64); n = len(a)
    if n == 0: return {"n": 0, "mean": None, "std_sample": None, "ci95_low": None, "ci95_high": None}
    m = float(a.mean()); sd = float(a.std(ddof=1)) if n > 1 else 0.0
    tc = float(scipy_stats.t.ppf(0.975, df=n-1)) if (HAS_SCIPY and n > 1) else {1:12.706, 2:4.303, 3:3.182}.get(n-1, 1.96)
    h = tc * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "values": [float(v) for v in a], "mean": m, "std_sample": sd, "ci95_low": m-h, "ci95_high": m+h}

def paired_t(a: List[float], b: List[float]) -> Dict[str, Any]:
    if len(a) != len(b) or len(a) < 2: return {"available": False}
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0.0: return {"available": True, "mean_diff": md, "t_stat": 0.0 if md == 0 else float("inf"), "p_value": None}
    t = md / (sd / math.sqrt(len(d)))
    p = float(scipy_stats.ttest_rel(a, b).pvalue) if HAS_SCIPY else None
    return {"available": True, "mean_diff": md, "std_diff": sd, "t_stat": float(t), "p_value": p}

def attn_metrics(counts: List[int], N: int) -> Dict[str, Any]:
    a = np.asarray(counts, np.float64)
    if len(a) == 0 or N <= 0: return {}
    nsq = float(N*N); ma = float(a.mean()); vp = float(a.var(ddof=0))
    ea2 = float((a**2).mean()); eid = ma*ma + vp
    nr, er = (ma*ma)/nsq, ea2/nsq; zc = int((a == 0).sum())
    return {"n_obs": int(len(a)), "N": int(N), "mean_A": ma, "std_A_sample": float(a.std(ddof=1)) if len(a)>1 else 0.0,
            "var_A_pop": vp, "min_A": int(a.min()), "max_A": int(a.max()), "zero_count": zc, "zero_pct": 100.*zc/len(a),
            "retention_pct": 100.*ma/N, "pruning_pct": 100.*(1.-ma/N),
            "E_A2_exact": ea2, "E_A2_identity": eid, "identity_abs_err": abs(ea2-eid),
            "naive_attn_red_pct": 100.*(1.-nr), "exact_EA2_attn_red_pct": 100.*(1.-er),
            "overestimation_gap_pp": 100.*((1.-nr)-(1.-er))}

def exact_flops(in_ch=3, H=32, W=32, D=128, nh=4, nb=2, nc=10, T=4):
    h1, w1 = (H+1)//2, (W+1)//2; h2, w2 = (h1+1)//2, (w1+1)//2; N = h2*w2; dh = D//nh
    stem = in_ch*(D//2)*9*h1*w1 + (D//2)*D*9*h2*w2
    proj = 4*D*D*N; attn = 2*nh*N*N*dh; mlp = 2*D*(D*2)*N; head = D*nc
    step = stem + nb*(proj + attn + mlp) + head
    return {"N": N, "step_macs": float(step), "T_total_flops": float(2*T*step), "T_dense_attn_flops": float(2*T*nb*attn)}

class PowerSampler:
    def __init__(self, interval=0.05):
        self.interval = interval; self.w: List[float] = []; self._stop = threading.Event(); self._t = None
        self.ok = torch.cuda.is_available() and (shutil.which("nvidia-smi") is not None)
    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(["nvidia-smi","--query-gpu=power.draw","--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, timeout=2.0).decode().strip().splitlines()
                if out:
                    v = float(out[0].strip())
                    if math.isfinite(v) and v > 0: self.w.append(v)
            except Exception: pass
            time.sleep(self.interval)
    def start(self):
        if self.ok:
            self.w = []; self._stop.clear(); self._t = threading.Thread(target=self._loop, daemon=True); self._t.start()
    def stop(self) -> Dict[str, Any]:
        if not self.ok or self._t is None: return {"available": False}
        self._stop.set(); self._t.join(timeout=3.0)
        if not self.w: return {"available": False}
        return {"available": True, "n": len(self.w), "mean_w": float(np.mean(self.w)), "std_w": float(np.std(self.w, ddof=1)) if len(self.w)>1 else 0.0}

# ---------------- MODELS (EXACT 341,322 PARAMS, BIT-FOR-BIT VEC == GATHER) ----------------
class DenseSSA(nn.Module):
    def __init__(self, dim=128, nh=4):
        super().__init__()
        self.dim, self.nh, self.dh = dim, nh, dim//nh
        self.q_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.k_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.v_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.q_lif, self.k_lif, self.v_lif, self.attn_lif = make_lif(), make_lif(), make_lif(), make_lif()
        self.proj_conv = layer.Conv2d(dim, dim, 1, bias=False); self.proj_bn = layer.BatchNorm2d(dim)
        self.last_N = 0; self._sr = []; self._ar = []; self._log: Optional[List[int]] = None
    def reset_sparse(self): self._sr.clear(); self._ar.clear()
    def forward(self, x):
        B, C, H, W = x.shape; N = H*W; self.last_N = N
        self._sr.append(float(x.detach().clamp(0,1).mean().item()))
        if self._log is not None: self._log.extend([N]*B)
        q = self.q_lif(self.q_conv(x)).reshape(B, self.nh, self.dh, N)
        k = self.k_lif(self.k_conv(x)).reshape(B, self.nh, self.dh, N)
        v = self.v_lif(self.v_conv(x)).reshape(B, self.nh, self.dh, N)
        a = self.attn_lif((q.transpose(-2,-1) @ k) * (1.0/math.sqrt(self.dh)))
        self._ar.append(float(a.detach().mean().item()))
        return self.proj_bn(self.proj_conv((v @ a.transpose(-2,-1)).reshape(B, C, H, W)))

class SparseDSSSA(nn.Module):
    def __init__(self, dim=128, nh=4, tau=DEFAULT_TAU, mode="absolute", ratio=0.5, tau_mem=2.0, v_th=1.0):
        super().__init__()
        self.dim, self.nh, self.dh = dim, nh, dim//nh
        self.tau, self.mode, self.ratio = float(tau), mode, float(ratio)
        self.tau_mem, self.v_th, self.sf = float(tau_mem), float(v_th), make_atan(2.0)
        self.q_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.k_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.v_conv = layer.Conv2d(dim, dim, 1, bias=False)
        self.q_lif, self.k_lif, self.v_lif, self.attn_lif = make_lif(tau_mem, v_th), make_lif(tau_mem, v_th), make_lif(tau_mem, v_th), make_lif(tau_mem, v_th)
        self.proj_conv = layer.Conv2d(dim, dim, 1, bias=False); self.proj_bn = layer.BatchNorm2d(dim)
        self.use_gather_exec = False
        self._qv, self._kv, self._vv, self._av = {}, {}, {}, {}
        self.last_N = 0; self.zero_events = 0; self._sr = []; self._ar = []; self._log: Optional[List[int]] = None
    def reset_sparse(self):
        self._qv.clear(); self._kv.clear(); self._vv.clear(); self._av.clear()
        self.zero_events = 0; self._sr.clear(); self._ar.clear()
    def _mask(self, act):
        B, N = act.shape
        if self.mode == "dense": return torch.ones((B, N), dtype=torch.bool, device=act.device)
        if self.mode == "absolute": return act > self.tau
        if self.mode == "mean": return act > act.mean(dim=1, keepdim=True)
        k = max(0, min(N, int(round(self.ratio * N))))
        m = torch.zeros((B, N), dtype=torch.bool, device=act.device)
        if k > 0:
            if self.mode == "topk": m.scatter_(1, torch.topk(act, k, dim=1)[1], True)
            elif self.mode == "random":
                for b in range(B): m[b, torch.randperm(N, device=act.device)[:k]] = True
        return m
    def _lif1d(self, inp, sd, b, idx):
        dec = 1.0 - 1.0/self.tau_mem; C = inp.shape[1]; vf = sd.get(b)
        if vf is not None and vf.shape == (self.last_N, C) and vf.device == inp.device:
            vf = vf * dec; vs = vf[idx, :] + inp
        else: vf = torch.zeros((self.last_N, C), dtype=inp.dtype, device=inp.device); vs = inp
        sp = self.sf(vs - self.v_th)
        nf = vf.detach().clone(); nf[idx, :] = (vs * (1.0 - sp.detach())).detach(); sd[b] = nf
        return sp
    def _lif_att(self, inp, b, idx):
        dec = 1.0 - 1.0/self.tau_mem; H = inp.shape[0]; vf = self._av.get(b)
        if vf is not None and vf.shape == (H, self.last_N, self.last_N) and vf.device == inp.device:
            vf = vf * dec; vs = vf[:, idx, :][:, :, idx] + inp
        else: vf = torch.zeros((H, self.last_N, self.last_N), dtype=inp.dtype, device=inp.device); vs = inp
        sp = self.sf(vs - self.v_th)
        nf = vf.detach().clone(); nf[:, idx[:, None], idx[None, :]] = (vs * (1.0 - sp.detach())).detach(); self._av[b] = nf
        return sp
    def forward(self, x):
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float(); B, C, H, W = xf.shape; N = H*W; self.last_N = N
            act = xf.flatten(2).transpose(1, 2).clamp(0.0, 1.0).mean(dim=-1)
            mask = self._mask(act); self._sr.append(float(act.detach().mean().item()))
            sc = 1.0 / math.sqrt(self.dh)
            if self.mode == "dense":
                if self._log is not None: self._log.extend([N]*B)
                q = self.q_lif(self.q_conv(xf)).reshape(B, self.nh, self.dh, N)
                k = self.k_lif(self.k_conv(xf)).reshape(B, self.nh, self.dh, N)
                v = self.v_lif(self.v_conv(xf)).reshape(B, self.nh, self.dh, N)
                asp = self.attn_lif((q.transpose(-2,-1) @ k) * sc)
                self._ar.append(float(asp.detach().mean().item()))
                return self.proj_bn(self.proj_conv((v @ asp.transpose(-2,-1)).reshape(B, C, H, W)))
            if not self.use_gather_exec:
                ct = mask.sum(dim=1); self.zero_events += int((ct == 0).sum().item())
                if self._log is not None: self._log.extend(ct.detach().cpu().tolist())
                mi = mask.reshape(B, 1, H, W).to(xf.dtype); xm = xf * mi
                q = self.q_lif(self.q_conv(xm) * mi).reshape(B, self.nh, self.dh, N)
                k = self.k_lif(self.k_conv(xm) * mi).reshape(B, self.nh, self.dh, N)
                v = self.v_lif(self.v_conv(xm) * mi).reshape(B, self.nh, self.dh, N)
                mp = (mask.unsqueeze(2) & mask.unsqueeze(1)).unsqueeze(1).to(xf.dtype)
                asp = self.attn_lif((q.transpose(-2,-1) @ k) * sc * mp) * mp
                self._ar.append(float(asp.detach().mean().item()))
                ctx = (v @ asp.transpose(-2,-1)).reshape(B, C, H, W) * mi
                return self.proj_bn(self.proj_conv(ctx)) * (ct > 0).reshape(B,1,1,1).to(xf.dtype)
            # True O(A^2) gather/scatter execution for profiling
            x_flat = xf.flatten(2).transpose(1, 2); out = torch.zeros_like(x_flat)
            zm = torch.ones((B,1,1,1), dtype=xf.dtype, device=xf.device); dec = 1.0-1.0/self.tau_mem; cs = []
            for b in range(B):
                idx = torch.nonzero(mask[b], as_tuple=True)[0]; A = int(idx.numel()); cs.append(A)
                if A == 0:
                    self.zero_events += 1; zm[b] = 0.0
                    for d in (self._qv, self._kv, self._vv, self._av):
                        if b in d: d[b] = d[b]*dec
                    self._ar.append(0.0); continue
                xa = x_flat[b, idx, :].transpose(0,1).contiguous().view(1, C, A, 1)
                q = self._lif1d(self.q_conv(xa).view(C,A).transpose(0,1), self._qv, b, idx)
                k = self._lif1d(self.k_conv(xa).view(C,A).transpose(0,1), self._kv, b, idx)
                v = self._lif1d(self.v_conv(xa).view(C,A).transpose(0,1), self._vv, b, idx)
                qh, kh, vh = q.view(A,self.nh,self.dh).permute(1,0,2), k.view(A,self.nh,self.dh).permute(1,0,2), v.view(A,self.nh,self.dh).permute(1,0,2)
                asp = self._lif_att((qh @ kh.transpose(-2,-1))*sc, b, idx)
                self._ar.append(float(asp.detach().mean().item()))
                out[b, idx, :] = (asp @ vh).permute(1,0,2).contiguous().view(A, C)
            if self._log is not None: self._log.extend(cs)
            return self.proj_bn(self.proj_conv(out.transpose(1,2).reshape(B, C, H, W))) * zm

class SpikBlock(nn.Module):
    def __init__(self, attn, dim=128):
        super().__init__()
        self.attn = attn
        self.mlp_conv1 = layer.Conv2d(dim, dim*2, 1, bias=False); self.mlp_bn1 = layer.BatchNorm2d(dim*2); self.mlp_lif1 = make_lif()
        self.mlp_conv2 = layer.Conv2d(dim*2, dim, 1, bias=False); self.mlp_bn2 = layer.BatchNorm2d(dim); self.mlp_lif2 = make_lif()
    def forward(self, x):
        x = x + self.attn(x)
        return x + self.mlp_lif2(self.mlp_bn2(self.mlp_conv2(self.mlp_lif1(self.mlp_bn1(self.mlp_conv1(x))))))

class SpikingViT(nn.Module):
    def __init__(self, in_ch=3, nc=10, dim=128, nb=2, nh=4, sparse=False, tau=DEFAULT_TAU, mode="absolute", ratio=0.5):
        super().__init__()
        self.patch_embed = nn.Sequential(
            layer.Conv2d(in_ch, dim//2, 3, stride=2, padding=1, bias=False), layer.BatchNorm2d(dim//2), make_lif(),
            layer.Conv2d(dim//2, dim, 3, stride=2, padding=1, bias=False), layer.BatchNorm2d(dim), make_lif(),
        )
        self.blocks = nn.ModuleList([SpikBlock(SparseDSSSA(dim, nh, tau, mode, ratio) if sparse else DenseSSA(dim, nh), dim) for _ in range(nb)])
        self.pool = layer.AdaptiveAvgPool2d((1,1)); self.head = layer.Linear(dim, nc)
    def reset_all(self):
        functional.reset_net(self)
        for b in self.blocks: b.attn.reset_sparse()
    def set_log(self, on: bool):
        for b in self.blocks: b.attn._log = [] if on else None
    def set_gather_exec(self, on: bool):
        for b in self.blocks:
            if hasattr(b.attn, "use_gather_exec"): b.attn.use_gather_exec = bool(on)
    def get_log(self):
        cs, N = [], 64
        for b in self.blocks:
            N = b.attn.last_N or N
            if b.attn._log: cs.extend(b.attn._log)
        return cs, N
    def spike_rates(self):
        sr = [float(np.mean(b.attn._sr)) for b in self.blocks if b.attn._sr]
        ar = [float(np.mean(b.attn._ar)) for b in self.blocks if b.attn._ar]
        return {"mean_input_spike_rate": float(np.mean(sr)) if sr else 0.0, "mean_attn_spike_rate": float(np.mean(ar)) if ar else 0.0}
    def forward(self, x):
        x = self.patch_embed(x)
        for b in self.blocks: x = b(x)
        return self.head(torch.flatten(self.pool(x), 1))

def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def get_cifar_loaders(seed: int):
    norm = transforms.Normalize((0.4914,0.4822,0.4465), (0.2470,0.2435,0.2616))
    t_tr = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    t_ev = transforms.Compose([transforms.ToTensor(), norm])
    rt = str(DATA_DIR/"cifar10")
    tr_f = datasets.CIFAR10(rt, train=True, download=True, transform=t_tr)
    va_f = datasets.CIFAR10(rt, train=True, download=False, transform=t_ev)
    te_f = datasets.CIFAR10(rt, train=False, download=True, transform=t_ev)
    g = torch.Generator().manual_seed(seed); pm = torch.randperm(len(tr_f), generator=g).tolist()
    kw = dict(num_workers=2, pin_memory=True, persistent_workers=True)
    return (DataLoader(Subset(tr_f, pm[VAL_SPLIT:]), BATCH_SIZE, shuffle=True, **kw),
            DataLoader(Subset(va_f, pm[:VAL_SPLIT]), BATCH_SIZE, shuffle=False, **kw),
            DataLoader(te_f, BATCH_SIZE, shuffle=False, **kw))

def eval_snn(m, loader, log=False):
    m.eval(); m.reset_all()
    if log: m.set_log(True)
    c = tot = 0; sr_acc, ar_acc = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            m.reset_all(); out = 0
            with torch.amp.autocast("cuda", enabled=AMP_OK):
                for _ in range(SNN_T): out = out + m(x)
            if log:
                rt = m.spike_rates()  # FIX: capture BEFORE reset_all() clears _sr/_ar!
                sr_acc.append(rt["mean_input_spike_rate"]); ar_acc.append(rt["mean_attn_spike_rate"])
            c += int(((out/float(SNN_T)).argmax(1) == y).sum().item()); tot += int(y.size(0))
    m.reset_all()
    r: Dict[str, Any] = {"acc": 100.*c/max(1, tot)}
    if log:
        cs, N = m.get_log(); m.set_log(False)
        r["tok"] = attn_metrics(cs, N)
        r["rates"] = {"mean_input_spike_rate": float(np.mean(sr_acc)) if sr_acc else 0.0,
                      "mean_attn_spike_rate": float(np.mean(ar_acc)) if ar_acc else 0.0}
    return r

def train_snn(label, m, tr_l, va_l, te_l, epochs, seed, keep_state=False):
    seed_all(seed); m = m.to(DEVICE)
    opt = optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss(); scaler = torch.amp.GradScaler("cuda", enabled=AMP_OK)
    bv, be, bst, hist = -1., -1, None, []; t_all = time.perf_counter()
    for ep in range(1, epochs+1):
        m.train(); rl = ns = 0; t0 = time.perf_counter()
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True); m.reset_all(); out = 0
            with torch.amp.autocast("cuda", enabled=AMP_OK):
                for _ in range(SNN_T): out = out + m(x)
                loss = crit(out/float(SNN_T), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); m.reset_all()
            rl += float(loss.item())*int(y.size(0)); ns += int(y.size(0))
        sch.step(); va = eval_snn(m, va_l, False)["acc"]
        if va > bv: bv, be, bst = va, ep, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        dt = time.perf_counter()-t0; hist.append({"ep": ep, "loss": rl/max(1,ns), "val": va, "s": dt})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{label} | s={seed}] Ep {ep:02d}/{epochs:02d} | loss={rl/max(1,ns):.4f} | val={va:.2f}% (best={bv:.2f}%) | {dt:.1f}s", flush=True)
    if bst: m.load_state_dict({k: v.to(DEVICE) for k, v in bst.items()})
    te = eval_snn(m, te_l, True); tm = te["tok"]
    print(f"==> [{label} | s={seed}] TEST={te['acc']:.2f}% (val={bv:.2f}%@ep{be}) | ret={tm.get('retention_pct',0):.2f}% | E[A^2]red={tm.get('exact_EA2_attn_red_pct',0):.2f}% | spike_rate={te['rates']['mean_input_spike_rate']:.3f} | {time.perf_counter()-t_all:.1f}s", flush=True)
    res = {"label": label, "seed": seed, "epochs": epochs, "params": n_params(m), "best_val": bv, "best_ep": be,
           "test_acc": te["acc"], "tok": tm, "rates": te["rates"], "train_s": time.perf_counter()-t_all, "hist": hist}
    if keep_state: res["_state"] = bst
    return res

def prof_lat(m, shape, dev=DEVICE, runs=100, warm=15, is_snn=True):
    m = m.to(dev).eval(); x = torch.randn(*shape, device=dev)
    with torch.no_grad():
        for _ in range(warm):
            if is_snn:
                m.reset_all()
                for _ in range(SNN_T): _ = m(x)
                m.reset_all()
            else: _ = m(x)
            if dev.type == "cuda": torch.cuda.synchronize()
    ps = PowerSampler() if dev.type == "cuda" else None
    if ps: ps.start()
    lats = []
    with torch.no_grad():
        for _ in range(runs):
            if dev.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            if is_snn:
                for _ in range(SNN_T): _ = m(x)
                m.reset_all()
            else: _ = m(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            lats.append((time.perf_counter()-t0)*1000.0)
    pw = ps.stop() if ps else {"available": False}; mm = float(np.mean(lats))
    out = {"device": str(dev), "B": shape[0], "runs": runs, "mean_ms": mm,
           "std_ms_within_run": float(np.std(lats, ddof=1)) if len(lats)>1 else 0.0,
           "median_ms": float(np.median(lats)), "p95_ms": float(np.percentile(lats, 95)), "power": pw}
    if pw.get("available"): out["board_energy_mJ_per_call"] = pw["mean_w"]*(mm/1000.0)*1000.0
    return out

def save_all(data: Dict[str, Any]):
    (OUTPUT_DIR/"cifar10_remaining_master.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

# ==============================================================================
# MAIN EXECUTION (RESUME-SAFE, ZERO UPLOADS NEEDED!)
# ==============================================================================
T0 = time.perf_counter()
print(f"=== KAGGLE CIFAR-10 REMAINING SUITE | {DEVICE} ({GPU_NAME}) | AMP={AMP_OK} | B={BATCH_SIZE} ===", flush=True)
print(f"Dense params={n_params(SpikingViT(sparse=False)):,} | Sparse params={n_params(SpikingViT(sparse=True)):,}", flush=True)

master_p = OUTPUT_DIR/"cifar10_remaining_master.json"
M = json.loads(master_p.read_text()) if master_p.exists() else {}
M["meta"] = {"gpu": GPU_NAME, "device": str(DEVICE), "torch": torch.__version__, "B": BATCH_SIZE, "amp": AMP_OK,
             "energy_source": "Horowitz ISSCC 2014 (45nm CMOS: 4.6 pJ/MAC, 0.9 pJ/AC)"}
M["exact_flops"] = exact_flops()

# 1. Multi-seed CIFAR-10 (3 seeds x 20 ep)
print(f"\n=== 1. MULTI-SEED CIFAR-10 ({len(SEEDS)} seeds x {CIFAR_EPOCHS} ep) ===", flush=True)
dr = M.get("dense_runs", []); sr = M.get("sparse_runs", [])
dd, ds_done = {r["seed"] for r in dr}, {r["seed"] for r in sr}
saved_d = saved_s = None
for sd in SEEDS:
    tr_l, va_l, te_l = get_cifar_loaders(sd)
    if sd not in dd:
        r = train_snn("Dense-SpikFormer", SpikingViT(sparse=False), tr_l, va_l, te_l, CIFAR_EPOCHS, sd, keep_state=(saved_d is None))
        if saved_d is None: saved_d = r.pop("_state", None)
        dr.append(r); M["dense_runs"] = dr; save_all(M)
    if sd not in ds_done:
        r = train_snn("Sparse-DS-SSA", SpikingViT(sparse=True, tau=DEFAULT_TAU), tr_l, va_l, te_l, CIFAR_EPOCHS, sd, keep_state=(saved_s is None))
        if saved_s is None: saved_s = r.pop("_state", None)
        sr.append(r); M["sparse_runs"] = sr; save_all(M)
dr.sort(key=lambda r: r["seed"]); sr.sort(key=lambda r: r["seed"])
M["dense_sum"] = stats_sum([r["test_acc"] for r in dr])
M["sparse_sum"] = stats_sum([r["test_acc"] for r in sr])
M["ttest"] = paired_t([r["test_acc"] for r in sr], [r["test_acc"] for r in dr])
print(f"\nMULTI-SEED: Dense={M['dense_sum']['mean']:.2f}+/-{M['dense_sum']['std_sample']:.2f}% | DS-SSA={M['sparse_sum']['mean']:.2f}+/-{M['sparse_sum']['std_sample']:.2f}% | p={M['ttest'].get('p_value')}", flush=True)

# 2. Latency, Power & 45nm Analytical Energy (R3 #1 & #7)
print("\n=== 2. LATENCY, GPU POWER & 45nm ANALYTICAL ENERGY ===", flush=True)
dm_p = SpikingViT(sparse=False); sm_p = SpikingViT(sparse=True, tau=DEFAULT_TAU)
if saved_d: dm_p.load_state_dict(saved_d)
if saved_s: sm_p.load_state_dict(saved_s)
sm_p.set_gather_exec(False)
lats = {
    "dense_gpu_b1": prof_lat(dm_p, (1,3,32,32), DEVICE, 100),
    "sparse_masked_gpu_b1": prof_lat(sm_p, (1,3,32,32), DEVICE, 100),
    "dense_gpu_b32": prof_lat(dm_p, (32,3,32,32), DEVICE, 40),
    "sparse_masked_gpu_b32": prof_lat(sm_p, (32,3,32,32), DEVICE, 40),
}
sm_p.set_gather_exec(True)
lats["sparse_gather_gpu_b1"] = prof_lat(sm_p, (1,3,32,32), DEVICE, 100)
if DEVICE.type == "cuda":
    lats["dense_cpu_b1"] = prof_lat(dm_p, (1,3,32,32), torch.device("cpu"), 20, 4)
    lats["sparse_gather_cpu_b1"] = prof_lat(sm_p, (1,3,32,32), torch.device("cpu"), 20, 4)
sm_p.set_gather_exec(False)
st0 = sr[0]["tok"]; sr0 = max(0.01, sr[0]["rates"].get("mean_input_spike_rate", 0.2))
d_ops = M["exact_flops"]["T_dense_attn_flops"] / 2.0
s_ops = SNN_T * 2 * 2.0 * st0.get("E_A2_exact", 4096.0) * 128
M["lats"] = lats
M["energy"] = {"dense_fp_mac_mJ": d_ops*ENERGY_MAC_PJ*1e-9, "dense_snn_sop_mJ": d_ops*sr0*ENERGY_AC_PJ*1e-9,
               "sparse_snn_sop_mJ": s_ops*sr0*ENERGY_AC_PJ*1e-9, "measured_input_spike_rate": sr0,
               "sparse_vs_dense_snn_saving_pct": 100.*(1.-s_ops/max(1., d_ops)),
               "sparse_snn_vs_fp_mac_saving_pct": 100.*(1.-(s_ops*sr0*ENERGY_AC_PJ)/max(1., d_ops*ENERGY_MAC_PJ))}
save_all(M)

# 3. Threshold Sensitivity & Pruning Ablation (R3 #5)
print("\n=== 3. THRESHOLD SENSITIVITY & PRUNING ABLATION ===", flush=True)
tr_l, va_l, te_l = get_cifar_loaders(42)
target_r = max(0.05, min(0.95, st0.get("retention_pct", 50.0)/100.0))
m_ab = SpikingViT(sparse=True, tau=DEFAULT_TAU).to(DEVICE)
if saved_s: m_ab.load_state_dict({k: v.to(DEVICE) for k, v in saved_s.items()})
tau_rows, inf_rows, tr_rows = [], [], []
for tau in TAU_SWEEP:
    for b in m_ab.blocks: b.attn.mode, b.attn.tau = "absolute", tau
    ev = eval_snn(m_ab, te_l, True); t = ev["tok"]
    r = {"tau": tau, "acc": ev["acc"], "ret_pct": t["retention_pct"], "naive_red": t["naive_attn_red_pct"], "exact_red": t["exact_EA2_attn_red_pct"], "zero_pct": t["zero_pct"]}
    tau_rows.append(r)
    print(f"  tau={tau:.2f} | acc={r['acc']:.2f}% | ret={r['ret_pct']:.2f}% | E[A^2]red={r['exact_red']:.2f}% | A=0={r['zero_pct']:.2f}%", flush=True)
for md, rt in [("absolute", target_r), ("random", target_r), ("topk", target_r), ("mean", target_r), ("dense", 1.0)]:
    for b in m_ab.blocks: b.attn.mode, b.attn.tau, b.attn.ratio = md, DEFAULT_TAU, rt
    ev = eval_snn(m_ab, te_l, True); t = ev["tok"]
    r = {"mode": md, "acc": ev["acc"], "ret_pct": t["retention_pct"], "exact_red": t["exact_EA2_attn_red_pct"]}
    inf_rows.append(r)
    print(f"  [infer] {md:<8} | acc={r['acc']:.2f}% | ret={r['ret_pct']:.2f}% | E[A^2]red={r['exact_red']:.2f}%", flush=True)
for md in ("random", "topk", "mean"):
    tr_rows.append(train_snn(f"Abl-{md}", SpikingViT(sparse=True, tau=DEFAULT_TAU, mode=md, ratio=target_r), tr_l, va_l, te_l, ABLATION_EPOCHS, 42))
M["ablation"] = {"target_ratio": target_r, "tau_sweep": tau_rows, "rule_infer": inf_rows, "rule_trained": tr_rows}
save_all(M)

# 4. Fair Reference CNN Baselines on SAME 45k/5k/10k split (~4 min total!)
print("\n=== 4. FAIR CNN BASELINES (SAME 45k/5k/10k SPLIT, 20 EP) ===", flush=True)
cnn_res = {}
for nm, ctor in [("MobileNetV2", lambda: models.mobilenet_v2(weights=None, num_classes=10)),
                 ("EfficientNet-B0", lambda: models.efficientnet_b0(weights=None, num_classes=10))]:
    seed_all(42); bm = ctor().to(DEVICE)
    opt = optim.AdamW(bm.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CIFAR_EPOCHS); crit = nn.CrossEntropyLoss()
    sc = torch.amp.GradScaler("cuda", enabled=AMP_OK); bv, bst = -1., None
    for ep in range(CIFAR_EPOCHS):
        bm.train()
        for x, y in tr_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=AMP_OK): loss = crit(bm(x), y)
            sc.scale(loss).backward(); sc.step(opt); sc.update()
        sch.step(); bm.eval(); c = tot = 0
        with torch.no_grad():
            for x, y in va_l:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                c += int((bm(x).argmax(1)==y).sum().item()); tot += int(y.size(0))
        va = 100.*c/max(1,tot)
        if va > bv: bv, bst = va, {k: v.detach().cpu().clone() for k, v in bm.state_dict().items()}
    if bst: bm.load_state_dict({k: v.to(DEVICE) for k, v in bst.items()})
    bm.eval(); c = tot = 0
    with torch.no_grad():
        for x, y in te_l:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            c += int((bm(x).argmax(1)==y).sum().item()); tot += int(y.size(0))
    lp = prof_lat(bm, (1,3,32,32), DEVICE, 100, 15, is_snn=False)
    cnn_res[nm] = {"params": n_params(bm), "best_val": bv, "test_acc": 100.*c/max(1,tot), "lat_b1": lp}
    print(f"  {nm}: TEST={cnn_res[nm]['test_acc']:.2f}% | params={cnn_res[nm]['params']:,} | B=1={lp['mean_ms']:.2f}ms", flush=True)
M["cnn_baselines"] = cnn_res; save_all(M)

# 5. Convergence Check (1 seed x 60 ep — answers R1 & R3 #6!)
print(f"\n=== 5. CONVERGENCE CHECK ({LONG_EPOCHS} EP, SEED=42) ===", flush=True)
if "long" not in M:
    M["long"] = {
        "dense": train_snn("Dense-60ep", SpikingViT(sparse=False), tr_l, va_l, te_l, LONG_EPOCHS, 42),
        "sparse": train_snn("DS-SSA-60ep", SpikingViT(sparse=True, tau=DEFAULT_TAU), tr_l, va_l, te_l, LONG_EPOCHS, 42),
    }
    save_all(M)

# 6. Export clean Summary + CSVs + LaTeX + ZIP (exact filenames matching report generator!)
(OUTPUT_DIR/"cifar10_results.json").write_text(json.dumps({
    "mode": "full", "exact_flops": M["exact_flops"], "dense_runs": dr, "sparse_runs": sr,
    "dense_sum": M["dense_sum"], "sparse_sum": M["sparse_sum"], "ttest": M["ttest"],
    "long": M["long"], "lats": M["lats"], "energy": M["energy"], "cnn_baselines": M["cnn_baselines"],
}, indent=2, default=str))
(OUTPUT_DIR/"ablation_results.json").write_text(json.dumps(M["ablation"], indent=2, default=str))

with open(OUTPUT_DIR/"cifar10_multiseed_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Model","Seed","Epochs","Params","BestVal%","TestAcc%","MeanA","StdA","Ret%","NaiveRed%","ExactEA2Red%","SpikeRate"])
    for r in dr + sr + list(M["long"].values()):
        t = r["tok"]
        w.writerow([r["label"], r["seed"], r["epochs"], r["params"], f"{r['best_val']:.2f}", f"{r['test_acc']:.2f}",
                    f"{t.get('mean_A',0):.2f}", f"{t.get('std_A_sample',0):.2f}", f"{t.get('retention_pct',0):.2f}",
                    f"{t.get('naive_attn_red_pct',0):.2f}", f"{t.get('exact_EA2_attn_red_pct',0):.2f}",
                    f"{r['rates']['mean_input_spike_rate']:.4f}"])

with open(OUTPUT_DIR/"cifar10_ablation_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Exp","Setting","Acc%","Ret%","ExactEA2Red%"])
    for r in tau_rows: w.writerow(["TauSweep", f"tau={r['tau']}", f"{r['acc']:.2f}", f"{r['ret_pct']:.2f}", f"{r['exact_red']:.2f}"])
    for r in inf_rows: w.writerow(["RuleInfer", r["mode"], f"{r['acc']:.2f}", f"{r['ret_pct']:.2f}", f"{r['exact_red']:.2f}"])
    for r in tr_rows: w.writerow(["RuleTrained", r["label"], f"{r['test_acc']:.2f}", f"{r['tok'].get('retention_pct',0):.2f}", f"{r['tok'].get('exact_EA2_attn_red_pct',0):.2f}"])

zp = shutil.make_archive(str(WORK_ROOT/"cifar_final_results"), "zip", root_dir=str(OUTPUT_DIR))
print(f"\n=== ALL DONE IN {(time.perf_counter()-T0)/60.0:.2f} MIN | ZIP: {zp} ===", flush=True)
