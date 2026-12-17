"""
Turnkey One-Click Reproduction Runner for KineShield
Modes:
  --mode eval          (default) Slices raw_datasets if needed, then runs all evaluations & figure scripts.
  --mode full          Re-slices all 129 sorties, retrains main + ablation models (seed=42), and runs all evaluations & figures.
  --mode hardware-only Runs real-world IEEE DataPort hardware evaluation (06_real_hardware_eval.py) & CPU benchmark (07_edge_benchmark.py).
"""

import argparse
import os
import subprocess
import sys


def run_step(script_name, work_dir):
    script_path = os.path.join(work_dir, script_name)
    print("\n" + "=" * 90)
    print(f"[RUN] {script_name}")
    print("=" * 90)
    result = subprocess.run([sys.executable, "-u", script_path], cwd=work_dir)
    if result.returncode != 0:
        raise RuntimeError(f"Step {script_name} failed with exit code {result.returncode}")


def main():
    parser = argparse.ArgumentParser(description="KineShield Turnkey Reproduction Pipeline")
    parser.add_argument(
        "--mode",
        choices=["eval", "full", "hardware-only"],
        default="eval",
        help="Execution mode: eval (default), full (re-slice + retrain + eval), or hardware-only.",
    )
    args = parser.parse_args()

    work_dir = os.path.dirname(os.path.abspath(__file__))

    if args.mode == "hardware-only":
        run_step("06_real_hardware_eval.py", work_dir)
        run_step("07_edge_benchmark.py", work_dir)
        print("\n[OK] Hardware-only verification finished successfully.")
        return

    if args.mode == "full":
        run_step("01_process_data.py", work_dir)
        run_step("02_train.py", work_dir)
    else:
        marker_chunk = os.path.join(work_dir, "datasets_60frame", "dataset_chunk_129.npz")
        if not os.path.exists(marker_chunk):
            print("[*] Derived datasets_60frame/ not found. Running 01_process_data.py first...")
            run_step("01_process_data.py", work_dir)

    for script in [
        "03_eval_main.py",
        "04_eval_ablation.py",
        "05_baseline_eval.py",
        "06_real_hardware_eval.py",
        "07_edge_benchmark.py",
        "generate_paper_figures.py",
    ]:
        run_step(script, work_dir)

    print("\n" + "=" * 90)
    print(f"[OK] KineShield '{args.mode}' reproduction pipeline completed successfully.")
    print("=" * 90)


if __name__ == "__main__":
    main()
