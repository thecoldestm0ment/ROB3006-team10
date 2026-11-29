"""Train the fixed model on folders 11–40 and print CSV-level test metrics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn

from .data_loader import TEST_IDS, TRAIN_IDS, load_dataset, load_dataset_with_records
from .metrics import classification_metrics
from .model_config import RANDOM_FOREST_PARAMS, THRESHOLD, make_model


def save_evaluation(output, records, probabilities, y_pred, scores, train_count):
    """Save the fixed model's predictions and environment without overwriting a run."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    targets = [output / name for name in ("predictions.csv", "metrics.json", "run.log")]
    if any(path.exists() for path in targets):
        raise FileExistsError(f"Evaluation files already exist in {output}; choose a new output directory")
    predictions = pd.DataFrame(records)
    predictions["probability_abnormal"] = probabilities
    predictions["y_pred"] = y_pred
    predictions.to_csv(targets[0], index=False, float_format="%.12g")
    payload = {
        "evaluation_scope": "previously_used_test_set_reference",
        "selection_basis": "development_group_cv_11_40; feature/model settings fixed before this run",
        "train_ids": list(TRAIN_IDS), "test_ids": list(TEST_IDS),
        "train_csv_count": train_count, "test_csv_count": len(records),
        "model": "RandomForestClassifier", "features": "Welch32_log10_relative_power",
        "rf_params": RANDOM_FOREST_PARAMS, "threshold": THRESHOLD,
        "metrics": scores, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    }
    targets[1].write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"학습 CSV: {train_count}", f"기존 시험 CSV: {len(records)}",
             "고정 모델: Welch 32대역, RF 200개, 리프 최소 2, 임계값 0.5",
             f"참고 시험 F1: {scores['f1']:.4f}", f"정밀도: {scores['precision']:.4f}",
             f"재현율: {scores['recall']:.4f}",
             f"혼동행렬 [[TN, FP], [FN, TP]]: [[{scores['tn']}, {scores['fp']}], [{scores['fn']}, {scores['tp']}]]",
             "1~10번은 이전 실험에서 개발 방향 논의에 참고한 기존 시험 데이터입니다."]
    targets[2].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="folder containing normal/ and abnormal/",
    )
    parser.add_argument("--output-dir", type=Path,
                        help="new directory for predictions.csv, metrics.json and run.log")
    args = parser.parse_args()
    root = args.data_root.expanduser()

    X_train, y_train = load_dataset(root, TRAIN_IDS)
    print(f"학습 데이터: 11~40번, CSV {len(y_train):,}개", flush=True)
    model = make_model()
    model.fit(X_train, y_train)

    # This run evaluates a fixed model on a previously used reference test set.
    X_test, y_test, records = load_dataset_with_records(root, TEST_IDS)
    probabilities = model.predict_proba(X_test)[:, 1]
    y_pred = (probabilities >= THRESHOLD).astype(np.int8)
    scores = classification_metrics(y_test, y_pred)

    print(f"시험 데이터: 1~10번, CSV {len(y_test):,}개")
    print("모델: Random Forest, Welch 32대역, random_state=42")
    print(f"시험 F1 (CSV 단위): {scores['f1']:.4f}")
    print(f"정밀도: {scores['precision']:.4f}")
    print(f"재현율: {scores['recall']:.4f}")
    print("혼동행렬 [[TN, FP], [FN, TP]]:")
    print(f"[[{scores['tn']}, {scores['fp']}], [{scores['fn']}, {scores['tp']}]]")
    print("참고: 1~10번은 프로젝트 이전 실험에서도 사용한 기존 시험 데이터입니다.")
    output = args.output_dir or Path("results") / ("reference_test_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    save_evaluation(output, records, probabilities, y_pred, scores, len(y_train))
    print(f"실행 기록 저장: {output}")


if __name__ == "__main__":
    main()
