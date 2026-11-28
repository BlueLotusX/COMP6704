#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    prepare(args.stage, args.batch_size)


if __name__ == "__main__":
    main()
