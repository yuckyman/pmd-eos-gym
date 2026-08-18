"""Deprecated — use: python -m run_train --task stairs"""
import run_train
import sys

if __name__ == "__main__":
    sys.argv = ["run_train", "--task", "stairs"] + sys.argv[1:]
    sys.exit(run_train.main())
