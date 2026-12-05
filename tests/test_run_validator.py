import csv
import json
import os
import tempfile
import unittest

from validate_stage1_run import validate_run


FIELDS = ["frame_index", "source_time_sec", "face_id", "inference_updated", "ema_label", "stabilized_label"]


def write_run(root, rows):
    with open(os.path.join(root, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"stable_emo_count": 3}, f)
    with open(os.path.join(root, "emotion_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class RunValidatorTests(unittest.TestCase):
    def test_valid_run_passes_and_does_not_count_carried_frames(self):
        rows = [
            {"frame_index": 0, "source_time_sec": 0.00, "face_id": 1, "inference_updated": 1, "ema_label": "neutral", "stabilized_label": "neutral"},
            {"frame_index": 1, "source_time_sec": 0.04, "face_id": 1, "inference_updated": 0, "ema_label": "neutral", "stabilized_label": "neutral"},
            {"frame_index": 2, "source_time_sec": 0.35, "face_id": 1, "inference_updated": 1, "ema_label": "happy", "stabilized_label": "neutral"},
            {"frame_index": 3, "source_time_sec": 0.39, "face_id": 1, "inference_updated": 0, "ema_label": "happy", "stabilized_label": "neutral"},
            {"frame_index": 4, "source_time_sec": 0.70, "face_id": 1, "inference_updated": 1, "ema_label": "happy", "stabilized_label": "neutral"},
            {"frame_index": 5, "source_time_sec": 0.74, "face_id": 1, "inference_updated": 0, "ema_label": "happy", "stabilized_label": "neutral"},
            {"frame_index": 6, "source_time_sec": 1.05, "face_id": 1, "inference_updated": 1, "ema_label": "happy", "stabilized_label": "happy"},
        ]
        with tempfile.TemporaryDirectory() as root:
            write_run(root, rows)
            report = validate_run(root)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["inference_updates"], 4)
        self.assertEqual(report["stabilized_switches"], 1)

    def test_switch_on_carried_forward_frame_fails(self):
        rows = [
            {"frame_index": 0, "source_time_sec": 0.00, "face_id": 1, "inference_updated": 1, "ema_label": "neutral", "stabilized_label": "neutral"},
            {"frame_index": 1, "source_time_sec": 0.04, "face_id": 1, "inference_updated": 0, "ema_label": "happy", "stabilized_label": "happy"},
        ]
        with tempfile.TemporaryDirectory() as root:
            write_run(root, rows)
            report = validate_run(root)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["switches_without_fresh_inference"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
