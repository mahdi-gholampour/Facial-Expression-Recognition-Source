#!/usr/bin/env python3
"""Validate temporal invariants in a Stage 1 run directory using stdlib only."""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

INVALID = {"", "…", "None", "nan"}
REQUIRED_COLUMNS = {
    "frame_index", "source_time_sec", "face_id", "inference_updated",
    "ema_label", "stabilized_label"
}


def is_valid_label(value):
    return (value or "").strip() not in INVALID


def validate_run(run_dir):
    csv_path = os.path.join(run_dir, "emotion_predictions.csv")
    metadata_path = os.path.join(run_dir, "run_metadata.json")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(f"Missing {metadata_path}")

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)
    required_count = int(metadata.get("stable_emo_count", 3))

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("emotion_predictions.csv contains no data rows")

    previous_stable = {}
    recent_inference_ema = defaultdict(list)
    inference_updates = 0
    switch_count = 0
    switches_without_inference = []
    underconfirmed_switches = []
    bad_update_values = []
    faces = set()

    for row_num, row in enumerate(rows, start=2):
        fid = str(row["face_id"])
        faces.add(fid)
        try:
            updated = int(float(row["inference_updated"]))
        except (TypeError, ValueError):
            bad_update_values.append(row_num)
            continue
        if updated not in (0, 1):
            bad_update_values.append(row_num)
            continue

        ema_label = (row.get("ema_label") or "").strip()
        stable = (row.get("stabilized_label") or "").strip()
        prev = previous_stable.get(fid)

        if updated == 1:
            inference_updates += 1
            if is_valid_label(ema_label):
                recent_inference_ema[fid].append(ema_label)
                recent_inference_ema[fid] = recent_inference_ema[fid][-required_count:]

        if is_valid_label(stable):
            if is_valid_label(prev) and stable != prev:
                switch_count += 1
                if updated != 1:
                    switches_without_inference.append({"csv_row": row_num, "face_id": fid, "from": prev, "to": stable})
                elif len(recent_inference_ema[fid]) < required_count or any(
                    label != stable for label in recent_inference_ema[fid][-required_count:]
                ):
                    underconfirmed_switches.append({"csv_row": row_num, "face_id": fid, "from": prev, "to": stable,
                                                    "recent_inference_ema": list(recent_inference_ema[fid])})
            previous_stable[fid] = stable

    issues = []
    if bad_update_values:
        issues.append(f"{len(bad_update_values)} invalid inference_updated values")
    if not inference_updates:
        issues.append("no inference updates were recorded")
    if switches_without_inference:
        issues.append(f"{len(switches_without_inference)} stabilized-label switches happened without a fresh inference")
    if underconfirmed_switches:
        issues.append(f"{len(underconfirmed_switches)} stabilized-label switches lack {required_count} consecutive matching inference updates")

    report = {
        "run_dir": os.path.abspath(run_dir),
        "rows": len(rows),
        "distinct_face_ids": len(faces),
        "inference_updates": inference_updates,
        "inference_update_ratio_rows_percent": round(100.0 * inference_updates / len(rows), 2),
        "stabilized_switches": switch_count,
        "switches_without_fresh_inference": switches_without_inference,
        "underconfirmed_switches": underconfirmed_switches,
        "invalid_update_rows": bad_update_values,
        "required_consecutive_inference_updates": required_count,
        "passed": not issues,
        "issues": issues,
        "note": "This checks temporal invariants in the saved log; it does not validate classification accuracy or prove generalization.",
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path to one evaluation_outputs/video_<source>_<timestamp> directory")
    parser.add_argument("--json", dest="json_path", help="Optional path to save the validation report JSON")
    args = parser.parse_args()
    report = validate_run(args.run_dir)
    printable = json.dumps(report, ensure_ascii=False, indent=2)
    print(printable)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as f:
            f.write(printable + "\n")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
