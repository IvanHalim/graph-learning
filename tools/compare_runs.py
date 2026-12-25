"""Compare a fresh full run with the supplied three-seed reference measurements."""

import argparse
import csv
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference"


def compare(folder, reference=REFERENCE):
    def read(path):
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    for filename in ["metrics.csv", "predictions.csv", "summary.csv"]:
        expected, actual = read(reference / filename), read(folder / filename)
        for line, (left, right) in enumerate(zip(expected, actual, strict=True), 2):
            if left.keys() != right.keys():
                raise ValueError(f"Different columns in {filename}")
            for key in left:
                if key in {"mean", "sample_sd", "value", "confidence"}:
                    same = np.isclose(float(left[key]), float(right[key]), rtol=1e-5, atol=2e-6)
                else:
                    same = left[key] == right[key]
                if not same:
                    raise ValueError(
                        f"{filename} line {line} {key} differs, expected {left[key]}, got {right[key]}"
                    )
        print(f"{len(actual)} rows match in {filename}")
    files = sorted((reference / "weights").glob("*.npz"))
    if len(files) != 18 or [p.name for p in files] != sorted(
        p.name for p in (folder / "weights").glob("*.npz")
    ):
        raise ValueError("Expected the same 18 weight archives")
    for path in files:
        with (
            np.load(path, allow_pickle=False) as a,
            np.load(folder / "weights" / path.name, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise ValueError(f"Parameter names differ in {path.name}")
            for name in a.files:
                np.testing.assert_allclose(
                    a[name], b[name], rtol=1e-5, atol=2e-6, err_msg=f"{path.name} {name}"
                )
    print(f"Parameters match for {len(files)} GCNs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    compare(args.folder)
