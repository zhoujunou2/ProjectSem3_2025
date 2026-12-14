"""Run the whole simulation -> preprocessing -> modelling pipeline."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for script in ["simulate_data.py", "preprocess.py", "train_models.py"]:
        print(f"\n=== Running {script} ===")
        subprocess.run([sys.executable, str(HERE / script)], check=True)


if __name__ == "__main__":
    main()
