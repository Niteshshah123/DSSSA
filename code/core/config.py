"""
config.py — Single Source of Truth for final_Paper (Colab T4 / Kaggle P100)
==========================================================================
Default mode is TEST_MODE = True (1 epoch everywhere!) so you can verify
that every dataset, GPU kernel, loss, mAP metric, and output file works
100% cleanly before spending GPU hours on full training.

When the 1-epoch test looks healthy, simply pass:
    python run_all_final.py --mode full
(or set TEST_MODE = False below).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# Flip to False only AFTER verifying the 1-epoch test run!
TEST_MODE: bool = True

# Base folders (auto-adapts to Colab [either Google account!] vs Kaggle vs Local)
if Path("/content").exists():
    WORK_ROOT = Path("/content")
    _drive_candidates = [
        Path("/content/drive/MyDrive/DataSet"),
        Path("/content/drive/MyDrive/extracted_dataset_from_colab"),
    ]
    DRIVE_GEN1_ROOT = next((p for p in _drive_candidates if p.exists()), _drive_candidates[0])
    GEN1_CACHE_DIR = Path("/content/gen1_cache")
elif Path("/kaggle/working").exists():
    WORK_ROOT = Path("/kaggle/working")
    DRIVE_GEN1_ROOT = Path("/kaggle/input")
    GEN1_CACHE_DIR = Path("/kaggle/working/gen1_cache")
else:
    WORK_ROOT = Path(".")
    DRIVE_GEN1_ROOT = Path("./gen1_data")
    GEN1_CACHE_DIR = Path("./gen1_cache")

OUTPUT_DIR = WORK_ROOT / "final_results"
DATA_DIR = WORK_ROOT / "final_data"

# Analytical energy constants (Horowitz, ISSCC 2014, 45 nm CMOS, 32-bit FP)
ENERGY_MAC_PJ: float = 4.6
ENERGY_AC_PJ: float = 0.9


@dataclass
class RunConfig:
    # Mode
    mode: str = "test" if TEST_MODE else "full"

    # Reproducibility
    seeds: List[int] = field(default_factory=lambda: [42] if TEST_MODE else [42, 123, 2024])
    event_seeds: List[int] = field(default_factory=lambda: [42] if TEST_MODE else [42, 123, 2024])

    # SNN / Transformer architecture (EXACT 341,322 params on CIFAR-10!)
    embed_dim: int = 128
    num_blocks: int = 2
    num_heads: int = 4
    snn_time_steps: int = 4
    lif_tau: float = 2.0
    lif_vth: float = 1.0
    dsssa_tau: float = 0.15

    # CIFAR-10 training (GPU-saturated batch size + AMP fp16)
    cifar_batch_size: int = 256
    cifar_epochs: int = 1 if TEST_MODE else 20
    cifar_long_epochs: int = 0 if TEST_MODE else 60
    cifar_val_size: int = 5000
    cifar_lr: float = 1e-3
    cifar_weight_decay: float = 1e-4

    # Ablation (R3 #5)
    tau_sweep: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.25, 0.40, 0.60])
    ablation_epochs: int = 1 if TEST_MODE else 20

    # Real Event-Camera SNN — NMNIST / DVS128 Gesture (R1, R3 #4)
    event_batch_size: int = 256
    event_epochs: int = 1 if TEST_MODE else 15
    event_frames_T: int = 4
    event_dsssa_tau: float = 0.05  # calibrated for sparse binary NMNIST digit strokes
    event_max_train: int = 2000 if TEST_MODE else 15000
    event_max_test: int = 500 if TEST_MODE else 4000

    # Prophesee Gen1 EDPS Detector (R1, R2, R3 #3, #8, #9)
    gen1_epochs: int = 1 if TEST_MODE else 25
    gen1_batch_size: int = 64
    gen1_window_ms: float = 50.0
    gen1_window_sweep_ms: List[float] = field(default_factory=lambda: [25.0, 50.0, 75.0, 100.0])
    gen1_num_bins: int = 10
    gen1_patch_size: int = 16
    gen1_embed_dim: int = 256
    gen1_num_heads: int = 8
    gen1_num_layers: int = 2
    gen1_ffn_dim: int = 512
    gen1_num_classes: int = 2
    gen1_lr: float = 3e-4
    gen1_weight_decay: float = 1e-2
    gen1_gate_threshold: float = 0.50
    gen1_score_thresh: float = 0.05  # standard low threshold for full COCO PR curve (prevents clipping early AP!)
    gen1_nms_iou: float = 0.40
    # Subset caps (keep small in Colab so Drive never fills disk or times out!)
    gen1_max_train_recs: int = 2 if TEST_MODE else 15
    gen1_max_val_recs: int = 1 if TEST_MODE else 4
    gen1_max_test_recs: int = 1 if TEST_MODE else 4
    gen1_max_windows_per_rec: int = 120 if TEST_MODE else 600  # annotated + sampled windows
    gen1_obj_pos_weight: float = 20.0   # fixes 1:100 bg:fg objectness collapse!
    gen1_aux_gate_weight: float = 1.5   # train-only supervision so EDPS keeps real objects!
    gen1_sparsity_weight: float = 0.15  # keeps token budget compact after warmup

    # GPU speed settings
    use_amp: bool = True
    num_workers: int = 2  # matches Colab's 2 CPU cores (avoids worker thrashing warning!)

    def apply_mode(self, mode: str) -> "RunConfig":
        self.mode = mode
        if mode == "test":
            self.seeds = [42]
            self.event_seeds = [42]
            self.cifar_epochs = 1
            self.cifar_long_epochs = 0
            self.ablation_epochs = 1
            self.event_epochs = 1
            self.event_max_train = 2000
            self.event_max_test = 500
            self.gen1_epochs = 1
            self.gen1_max_train_recs = 2
            self.gen1_max_val_recs = 1
            self.gen1_max_test_recs = 1
            self.gen1_max_windows_per_rec = 120
        elif mode == "full":
            # Tuned for safe ~2.2 hr Colab T4 Session 2 (still 3-seed paired stats!)
            self.seeds = [42, 123, 2024]
            self.event_seeds = [42, 123, 2024]
            self.cifar_epochs = 20
            self.cifar_long_epochs = 0
            self.ablation_epochs = 10
            self.event_epochs = 8
            self.event_max_train = 8000
            self.event_max_test = 2500
            self.gen1_epochs = 25
            self.gen1_max_train_recs = 15
            self.gen1_max_val_recs = 4
            self.gen1_max_test_recs = 4
            self.gen1_max_windows_per_rec = 180  # ~2700 pre-voxelized fp16 train windows (~4 GB SSD, ultra-fast!)
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'test' or 'full'")
        return self
