"""Quick environment and dataset check for Colab <-> GitHub workflow."""

import argparse
import os
import sys


def check_environment(data_dir: str) -> None:
    """Verify Python packages, GPU availability, and competition data files."""
    print(f"Python: {sys.version.split()[0]}")
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
        print(f"PyTorch: {torch.__version__} | Device: {gpu}")
    except ImportError:
        print("PyTorch: not installed")

    expected = ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]
    print(f"\nChecking DATA_DIR: {data_dir}")
    for fname in expected:
        fpath = os.path.join(data_dir, fname)
        if os.path.exists(fpath):
            size_mb = os.path.getsize(fpath) / 1e6
            print(f"  [OK] {fname:24s} ({size_mb:.2f} MB)")
        else:
            print(f"  [MISSING] {fname}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Colab environment and dataset files.")
    parser.add_argument(
        "--data-dir",
        default="/content/drive/MyDrive/hackathon-ia-pucp-2026",
        help="Path to folder containing train.npz, test.npz, static.npz, sample_submission.csv",
    )
    args = parser.parse_args()
    check_environment(args.data_dir)
