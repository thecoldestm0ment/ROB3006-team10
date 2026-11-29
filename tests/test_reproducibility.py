"""Small regression checks for evaluation provenance and result preservation."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from final_submission.src.audit_data_overlap import signal_fingerprints
from final_submission.src.data_loader import load_dataset_with_records
from final_submission.src.metrics import classification_metrics
from final_submission.src.run_final_test import save_evaluation
from src.run_experiments_v3 import _mark_final_candidate
from src.run_experiments_v5 import write_report


class ReproducibilityTests(unittest.TestCase):
    def test_record_identity_stays_aligned_with_csv_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(1024) / 400
            for name, frequency in (("normal", 35), ("abnormal", 100)):
                p = root / name / "11" / "time_vib"
                p.mkdir(parents=True)
                np.savetxt(p / "example.csv", np.column_stack([t, np.sin(2*np.pi*frequency*t)]), delimiter=",")
            features, labels, records = load_dataset_with_records(root, (11,))
            self.assertEqual(features.shape, (2, 32))
            self.assertEqual(labels.tolist(), [0, 1])
            self.assertEqual([row["y_true"] for row in records], labels.tolist())
            self.assertEqual(records[0]["path"], "normal/11/time_vib/example.csv")
            self.assertNotEqual(int(np.argmax(features[0])), int(np.argmax(features[1])))

    def test_overlap_definitions_distinguish_exact_and_affine_signals(self):
        signal = np.array([0., 1., -2., 3., 2.])
        exact, affine = signal_fingerprints(signal)
        shifted_exact, shifted_affine = signal_fingerprints(signal * 2 + 7)
        self.assertNotEqual(exact, shifted_exact)
        self.assertEqual(affine, shifted_affine)
        self.assertNotEqual(affine, signal_fingerprints(signal[::-1])[1])

    def test_saved_prediction_metrics_and_environment_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            records = [{"path": "normal/1/a.csv", "group": 1, "y_true": 0},
                       {"path": "abnormal/1/b.csv", "group": 1, "y_true": 1}]
            predicted = np.array([1, 1])
            scores = classification_metrics(np.array([0, 1]), predicted)
            save_evaluation(directory, records, np.array([.6, .8]), predicted, scores, 10)
            rows = pd.read_csv(Path(directory) / "predictions.csv")
            saved = json.loads((Path(directory) / "metrics.json").read_text())
            self.assertEqual(saved["metrics"], classification_metrics(rows.y_true, rows.y_pred))
            self.assertEqual(saved["evaluation_scope"], "previously_used_test_set_reference")
            self.assertEqual(saved["metrics"]["fp"], 1)
            self.assertIn("scikit-learn", saved["versions"])
            original = (Path(directory) / "predictions.csv").read_bytes()
            with self.assertRaises(FileExistsError):
                save_evaluation(directory, records, np.array([.1, .2]), predicted, scores, 10)
            self.assertEqual(original, (Path(directory) / "predictions.csv").read_bytes())

    def test_cv_report_keeps_separate_manual_experiment_record(self):
        splits = {"v3_outer_folds": [], "seed_42": [], "seed_73": []}
        summary = pd.DataFrame([{"method": method, **{name: score for name in splits},
                                 "mean_oof_f1": score, "mean_train_f1": 1., "mean_train_oof_gap": 1-score}
                                for method, score in (("welch_32", .99), ("welch_32_plus_v3", .97))])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / "experiment.md").write_text("Historical test evidence stays here")
            write_report(p, summary, splits, 12)
            self.assertEqual((p / "experiment.md").read_text(), "Historical test evidence stays here")
            self.assertTrue((p / "cv_report.md").exists())

    def test_final_flag_follows_selected_family_not_largest_candidate_cv(self):
        rows = pd.DataFrame([{"model": model, "feature_set": "same", "selected_params": "{}",
                              "threshold": .5, "selected_as_final": False}
                             for model in ("RBF SVM", "Random Forest")])
        result = _mark_final_candidate(rows, rows.iloc[1].to_dict())
        self.assertEqual(result.selected_as_final.tolist(), [False, True])
        with self.assertRaises(ValueError):
            _mark_final_candidate(pd.concat([rows, rows.iloc[[1]]]), rows.iloc[1].to_dict())


if __name__ == "__main__":
    unittest.main()
