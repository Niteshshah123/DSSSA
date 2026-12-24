"""
run_all_final.py — One-Command Orchestrator for final_Paper
============================================================
Usage:
  1. 1-Epoch verification test (FAST, ~3-5 min on T4 GPU):
         python run_all_final.py --mode test
  2. Full publication training (after test succeeds!):
         python run_all_final.py --mode full
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(script: str, extra_args: list[str] = []) -> None:
    cmd = [sys.executable, "-u", str(HERE / script)] + extra_args
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    dt = (time.perf_counter() - t0) / 60.0
    if res.returncode != 0:
        raise RuntimeError(f"Step '{script}' failed with exit code {res.returncode} after {dt:.2f} min.")
    print(f"<<< FINISHED {script} in {dt:.2f} min.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "full"], default="test")
    ap.add_argument("--skip-gen1", action="store_true")
    ap.add_argument("--skip-snn", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print("=" * 76, flush=True)
    print(f"FINAL_PAPER ORCHESTRATOR | mode={args.mode}", flush=True)
    print("=" * 76, flush=True)

    _run("verify_dataset_and_gpu.py")
    if not args.skip_gen1:
        _run("train_gen1_edps.py", ["--mode", args.mode])
    if not args.skip_snn:
        _run("train_cifar10_and_event.py", ["--mode", args.mode])
    _run("generate_paper_report.py")

    print(f"\n=== ALL DONE IN {(time.perf_counter() - t_all)/60.0:.2f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
