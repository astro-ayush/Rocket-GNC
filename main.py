"""
main.py — Master runner for GNC Fitment Evaluation

Run individual subtasks or all together.

Usage:
    python main.py --task 1
    python main.py --task 2
    python main.py --task 3
    python main.py --task 4
    python main.py --task 5
    python main.py --all
"""

import argparse
import subprocess
import sys
import time

# Mapping of subtasks to scripts
TASK_FILES = {
    "1": "simulate.py",
    "2": "simulate_ekf.py",
    "3": "analysis_covariance.py",
    "4": "simulate_optimal.py",
    "5": "monte_carlo.py"
}

def run_script(script_name):
    print("\n" + "="*60)
    print(f"▶ Running: {script_name}")
    print("="*60)
    result = subprocess.run([sys.executable, script_name])

    if result.returncode != 0:
        print(f"❌ Error while running {script_name}")
    else:
        print(f"✅ Completed {script_name}")

def main():
    parser = argparse.ArgumentParser(
        description="Run GNC Fitment Evaluation Subtasks"
    )

    parser.add_argument(
        "--task",
        choices=["1", "2", "3", "4", "5"],
        help="Run a specific subtask"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all subtasks sequentially"
    )

    args = parser.parse_args()

    if args.all:
        for task_id in ["1", "2", "3", "4", "5"]:
            run_script(TASK_FILES[task_id])

    elif args.task:
        run_script(TASK_FILES[args.task])

    else:
        print("⚠ Please specify --task {1-5} or use --all")

if __name__ == "__main__":
    start_time = time.time()
    main()
    stop_time = time.time()

    print(f"\nExecution Time to complete all tracks: {stop_time - start_time:.2f} seconds")