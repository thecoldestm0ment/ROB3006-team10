"""Audit cross-split duplicate files/signals without fitting or selecting a model."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import LABELS, TEST_IDS, TRAIN_IDS


def signal_fingerprints(values):
    """Exact float64 signal and centered/RMS-normalized signal rounded to 12 decimals."""
    signal = np.asarray(values, dtype=np.float64)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Expected one finite vibration signal")
    exact = hashlib.sha256(signal.astype("<f8").tobytes()).hexdigest()
    centered = signal - signal.mean()
    rms = float(np.sqrt(np.mean(centered ** 2)))
    normalized = centered / rms if rms > np.finfo(float).eps else np.zeros_like(centered)
    normalized = np.round(normalized, 12)
    normalized[normalized == 0] = 0.0  # Canonicalize signed zero.
    affine = hashlib.sha256(normalized.astype("<f8").tobytes()).hexdigest()
    return exact, affine


def audit(root):
    root = Path(root)
    kinds = ("file_bytes", "exact_vibration_float64", "centered_rms_round12")
    train_hashes = {kind: defaultdict(list) for kind in kinds}
    matches = {kind: [] for kind in kinds}
    totals = {}
    for split, ids in (("train", TRAIN_IDS), ("test", TEST_IDS)):
        count = 0
        for class_name in LABELS:
            for group in ids:
                files = sorted((root / class_name / str(group) / "time_vib").glob("*.csv"))
                if not files:
                    raise FileNotFoundError(f"Missing {class_name}/{group}/time_vib CSVs")
                for path in files:
                    raw = path.read_bytes()
                    frame = pd.read_csv(path, header=None).to_numpy(dtype=np.float64)
                    if frame.ndim != 2 or frame.shape[1] != 2 or not np.isfinite(frame).all():
                        raise ValueError(f"Expected two finite columns in {path}")
                    exact, normalized = signal_fingerprints(frame[:, 1])
                    hashes = (hashlib.sha256(raw).hexdigest(), exact, normalized)
                    name = path.relative_to(root).as_posix()
                    for kind, digest in zip(kinds, hashes):
                        if split == "train":
                            train_hashes[kind][digest].append(name)
                        elif digest in train_hashes[kind]:
                            matches[kind].append({"test_path": name, "train_paths": train_hashes[kind][digest]})
                    count += 1
        totals[split] = count
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_ids": list(TRAIN_IDS), "test_ids": list(TEST_IDS), "csv_counts": totals,
            "definitions": {"file_bytes": "SHA256 of original CSV bytes",
                            "exact_vibration_float64": "SHA256 of little-endian float64 vibration column, including length",
                            "centered_rms_round12": "subtract mean, divide by RMS, round to 12 decimals, canonicalize zero, hash float64"},
            "cross_split_matching_test_csv_counts": {kind: len(rows) for kind, rows in matches.items()},
            "matches": matches,
            "scope": "Cross-split equality checks only; measurement-condition dependence requires separate analysis."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = audit(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["cross_split_matching_test_csv_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
