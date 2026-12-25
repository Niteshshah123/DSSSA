"""Colab/T4 inference benchmark for the Phase 3 Gen1 spiking detectors.

Uses fixed-seed synthetic signed voxel tensors at the real Gen1 dimensions.
It measures forward execution only, not detection quality or energy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "core"))

from config import RunConfig
from gen1_fast_pipeline import FastEDPSDetector
from gen1_spiking import Gen1SparseGatherAttention, Gen1SpikingEDPSDetector


class UtilSampler:
    """Optional NVML sampler; unavailable NVML never changes benchmark timing."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.nvml = None
        self.handle = None
        try:
            import pynvml
            self.nvml = pynvml
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        except Exception as exc:
            self.error = str(exc)
            self.nvml = None

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            try:
                value = self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
                self.samples.append(int(value))
            except Exception as exc:
                self.error = str(exc)
                return
            self.stop_event.wait(self.interval_s)

    def start(self) -> None:
        if self.nvml is not None:
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()

    def close(self) -> dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        result = {
            "sample_count": len(self.samples),
            "mean_gpu_utilization_pct": (
                statistics.mean(self.samples) if self.samples else None
            ),
            "max_gpu_utilization_pct": max(self.samples) if self.samples else None,
            "unavailable_reason": self.error if not self.samples else None,
        }
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass
        return result


def make_input(batch_size: int, seed: int) -> torch.Tensor:
    """Fixed-seed sparse signed synthetic voxels, identical across variants."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch_size, 10, 240, 304)
    occupied = torch.rand(shape, generator=generator) < 0.02
    values = torch.randn(shape, generator=generator) * 1.5
    return torch.where(occupied, values, torch.zeros_like(values))


def verify_phase2(cfg: RunConfig, vox_cpu: torch.Tensor) -> dict[str, Any]:
    device = torch.device("cuda")
    model = FastEDPSDetector(cfg, sensor_h=240, sensor_w=304).to(device).eval()
    results: dict[str, Any] = {}
    try:
        for filename in ("gen1_dense_best.pt", "gen1_edps_best.pt"):
            checkpoint = ROOT / "models" / "gen1_edps_vit" / filename
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            vox = vox_cpu[:1].to(device)
            with torch.inference_mode():
                pred = model(
                    vox, min_keep_ratio=0.25, max_keep_ratio=0.60, prune=True
                )
            torch.cuda.synchronize()
            expected = {
                "cls_logits": (1, 285, 2),
                "obj_logits": (1, 285),
                "ltrb_raw": (1, 285, 4),
                "qual_logits": (1, 285),
            }
            for key, shape in expected.items():
                assert tuple(pred[key].shape) == shape, (filename, key, pred[key].shape)
                assert torch.isfinite(pred[key]).all(), (filename, key, "nonfinite")
            results[filename] = {"strict_load": True, "finite_forward": True}
            del pred, vox
    finally:
        del model
        torch.cuda.empty_cache()
    return results


def flatten_counts(nested: list[list[list[int]]]) -> list[int]:
    return [int(value) for step in nested for layer in step for value in layer]


def output_metrics(
    output: dict[str, Any], batch_size: int, cfg: RunConfig, variant: str
) -> dict[str, Any]:
    n, heads = 285, cfg.gen1_num_heads
    steps, layers = cfg.gen1_num_bins, cfg.gen1_num_layers
    edps = output["edps_mask"]
    dsssa_union = output["dsssa_mask"]
    combined = output["hard_mask"]
    edps_counts = [int(v) for v in edps.sum(dim=1).detach().cpu().tolist()]
    union_counts = [int(v) for v in dsssa_union.sum(dim=1).detach().cpu().tolist()]
    nested = output["dsssa_active_counts"]
    active_counts = flatten_counts(nested)

    if not active_counts:
        raise RuntimeError(f"{variant}: model returned no active-count observations")
    if variant == "sparse" and max(active_counts) == 0:
        raise RuntimeError(
            "Sparse benchmark selected A=0 for every sample/step/layer. "
            "Refusing to report empty attention as a sparse performance result."
        )

    per_step_conditional = []
    if variant == "sparse":
        for step in nested:
            for layer_counts in step:
                for batch_index, count in enumerate(layer_counts):
                    per_step_conditional.append(
                        int(count) / max(1, edps_counts[batch_index])
                    )

    dense_pairs = batch_size * steps * layers * n * n
    actual_pairs = (
        dense_pairs if variant == "dense"
        else int(output["dsssa_attention_pairs"])
    )

    def count_stats(values: list[int]) -> dict[str, Any]:
        return {
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }

    return {
        "edps_retention_ratio": statistics.mean(v / n for v in edps_counts),
        "dsssa_mode": "topk" if variant == "sparse" else None,
        "dsssa_ratio_of_edps_candidates": 0.5 if variant == "sparse" else None,
        "dsssa_conditional_union_retention_ratio": (
            statistics.mean(
                union_counts[b] / max(1, edps_counts[b]) for b in range(batch_size)
            ) if variant == "sparse" else None
        ),
        "dsssa_conditional_retention_mean_over_steps_layers": (
            statistics.mean(per_step_conditional) if per_step_conditional else None
        ),
        "combined_retention_ratio": float(
            combined.sum(dim=1).float().mean().item() / n
        ),
        "edps_active_tokens_per_sample": edps_counts,
        "dsssa_active_tokens_per_step_layer_sample": count_stats(active_counts),
        "dsssa_active_counts_raw": nested,
        "attention_matrix_shape": (
            [batch_size, heads, n, n] if variant == "dense"
            else "per sample/step/layer [heads,A,A]"
        ),
        "attention_pair_products": actual_pairs,
        "attention_matrix_scalar_entries": actual_pairs * heads,
        "dense_reference_pair_products": dense_pairs,
        "pair_product_reduction_pct": 100.0 * (1.0 - actual_pairs / dense_pairs),
    }


def validate_sparse_gather(
    model: Gen1SpikingEDPSDetector, vox: torch.Tensor
) -> tuple[dict[str, Any], dict[int, list[int]]]:
    """Confirm Q/K/V Conv2d sees A-wide gathered tensors, outside timing."""
    observed: dict[int, list[int]] = {}
    hooks = []
    sparse_modules = [
        module for module in model.modules()
        if isinstance(module, Gen1SparseGatherAttention)
    ]
    for index, module in enumerate(sparse_modules):
        observed[index] = []
        hooks.append(module.q_conv.register_forward_hook(
            lambda _module, inputs, _output, i=index: observed[i].append(
                int(inputs[0].shape[-2] * inputs[0].shape[-1])
            )
        ))
    try:
        with torch.inference_mode():
            output = model(
                vox, min_keep_ratio=0.25, max_keep_ratio=0.60, prune=True
            )
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()

    nested = output["dsssa_active_counts"]
    projected = []
    for index in range(len(sparse_modules)):
        expected_for_layer = [
            int(value) for step in nested for value in step[index]
        ]
        if observed[index] != expected_for_layer:
            raise RuntimeError(
                f"Gather verification mismatch in layer {index}: Q projection "
                f"widths {observed[index]} vs active counts {expected_for_layer}"
            )
        projected.extend(observed[index])
    if not any(projected):
        raise RuntimeError("Gather verification observed no nonzero active token set")
    return output, observed


def benchmark_one(
    cfg: RunConfig,
    variant: str,
    batch_size: int,
    vox_cpu: torch.Tensor,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    device = torch.device("cuda")
    model = None
    vox = None
    sampler = UtilSampler()
    try:
        torch.cuda.empty_cache()
        torch.manual_seed(202604)
        model = Gen1SpikingEDPSDetector(
            cfg,
            sensor_h=240,
            sensor_w=304,
            variant=variant,
            sparse_mode="topk",
            sparse_ratio=0.5,
        ).to(device).eval()
        vox = vox_cpu.to(device)
        torch.cuda.synchronize()

        gather_check = None
        if variant == "sparse":
            check_output, _ = validate_sparse_gather(model, vox)
            gather_check = {
                "qkv_projected_token_count_matches_active_A": True,
                "nonzero_gather_confirmed": True,
                "pair_products": int(check_output["dsssa_attention_pairs"]),
            }
            del check_output

        with torch.inference_mode():
            for _ in range(warmup):
                out = model(
                    vox, min_keep_ratio=0.25, max_keep_ratio=0.60, prune=True
                )
            torch.cuda.synchronize()
            del out
            base_allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

            latencies_ms = []
            sampler.start()
            last_out = None
            for _ in range(repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                last_out = model(
                    vox, min_keep_ratio=0.25, max_keep_ratio=0.60, prune=True
                )
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - start) * 1000.0)

        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        output_keys = ("cls_logits", "obj_logits", "ltrb_raw", "qual_logits")
        finite = all(bool(torch.isfinite(last_out[key]).all().item()) for key in output_keys)
        if not finite:
            raise RuntimeError(f"{variant} produced non-finite outputs")
        metrics = output_metrics(last_out, batch_size, cfg, variant)
        utilization = sampler.close()
        sorted_times = sorted(latencies_ms)
        result = {
            "variant": variant,
            "batch_size": batch_size,
            "warmup_iterations": warmup,
            "timed_iterations": repeats,
            "latency_ms_per_batch_median": statistics.median(latencies_ms),
            "latency_ms_per_batch_mean": statistics.mean(latencies_ms),
            "latency_ms_per_batch_p95": sorted_times[
                max(0, math.ceil(0.95 * len(sorted_times)) - 1)
            ],
            "latency_ms_per_window_median": statistics.median(latencies_ms) / batch_size,
            "peak_gpu_allocated_bytes": peak_allocated,
            "peak_gpu_reserved_bytes": peak_reserved,
            "model_plus_input_allocated_bytes_before_timing": base_allocated,
            "peak_incremental_allocated_bytes": max(0, peak_allocated - base_allocated),
            "gpu_utilization": utilization,
            "finite_outputs": finite,
            "gather_execution_check": gather_check,
            **metrics,
        }
        return result
    finally:
        sampler.close()
        if model is not None:
            del model
        if vox is not None:
            del vox
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", default="/content/phase3_gpu_benchmark.json")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("warmup and repeats must both be at least one")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to run a CPU benchmark")
    gpu_name = torch.cuda.get_device_name(0)
    if "T4" not in gpu_name.upper():
        raise RuntimeError(f"Expected Tesla T4; found {gpu_name}")

    cfg = RunConfig()
    assert (cfg.gen1_num_bins, cfg.gen1_embed_dim, cfg.gen1_num_heads) == (10, 256, 8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if not batch_sizes or batch_sizes[0] != 1 or any(value < 1 for value in batch_sizes):
        raise ValueError("batch sizes must be positive and start with 1")

    inputs = {batch: make_input(batch, 5300 + batch) for batch in batch_sizes}
    phase2 = verify_phase2(cfg, inputs[1])
    rows = []
    for batch_size in batch_sizes:
        for variant in ("dense", "sparse"):
            try:
                row = benchmark_one(
                    cfg, variant, batch_size, inputs[batch_size],
                    args.warmup, args.repeats,
                )
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                row = {
                    "variant": variant,
                    "batch_size": batch_size,
                    "status": "CUDA_OOM",
                    "error": str(exc),
                }
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    try:
        spikingjelly_version = version("spikingjelly")
    except PackageNotFoundError:
        spikingjelly_version = "unknown"
    report = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "spikingjelly": spikingjelly_version,
        "sensor_hw": [240, 304],
        "bins": cfg.gen1_num_bins,
        "patches": 285,
        "embedding_dim": cfg.gen1_embed_dim,
        "heads": cfg.gen1_num_heads,
        "layers": cfg.gen1_num_layers,
        "input_kind": "fixed-seed sparse signed synthetic voxels; not Gen1 data",
        "sparse_benchmark_selection": "topk 50% of EDPS-eligible tokens",
        "phase2_strict_checkpoint_checks": phase2,
        "rows": rows,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()
