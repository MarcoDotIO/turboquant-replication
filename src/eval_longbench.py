#!/usr/bin/env python3
"""Score LongBench predictions.

Reads JSONL prediction files produced by ``run_longbench.py`` and computes
per-task and overall-average scores using the metric functions in ``metrics.py``.

Usage examples
--------------
# Score a single configuration:
    python eval_longbench.py --pred_dir ../results/predictions/k16_v16

# Score with explicit output path:
    python eval_longbench.py --pred_dir ../results/predictions/k4_v4 \
                             --output ../results/scores/k4_v4.json

# Compare multiple configurations:
    for d in ../results/predictions/k*; do
        python eval_longbench.py --pred_dir "$d"
    done
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from metrics import compute_score


def score_predictions(pred_dir: Path) -> dict[str, float]:
    """Score all JSONL files in *pred_dir* and return per-task percentages.

    Parameters
    ----------
    pred_dir : Path
        Directory containing ``<task_name>.jsonl`` files.

    Returns
    -------
    dict[str, float]
        Mapping from task name to score (0--100), plus an ``"average"`` key.
    """
    scores: dict[str, float] = {}

    jsonl_files = sorted(pred_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"Warning: no JSONL files found in {pred_dir}", file=sys.stderr)
        return scores

    for jsonl_file in jsonl_files:
        task_name = jsonl_file.stem

        lines = jsonl_file.read_text().strip().split("\n")
        if not lines or lines == [""]:
            print(f"  Skipping empty file: {jsonl_file.name}", file=sys.stderr)
            continue

        preds = []
        for line_no, line in enumerate(lines, start=1):
            try:
                preds.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"  Warning: skipping malformed JSON at "
                    f"{jsonl_file.name}:{line_no}: {exc}",
                    file=sys.stderr,
                )

        if not preds:
            continue

        task_scores: list[float] = []
        for p in preds:
            prediction = p.get("pred", "")
            ground_truths = p.get("answers", [])

            # Defensive: ensure ground_truths is a list of strings
            if isinstance(ground_truths, str):
                ground_truths = [ground_truths]
            ground_truths = [str(gt) for gt in ground_truths if gt]

            if not ground_truths:
                task_scores.append(0.0)
                continue

            try:
                score = compute_score(prediction, ground_truths, task_name)
            except ValueError:
                # Unknown task -- fall back to token-level F1
                from metrics import qa_f1_score
                score = max(qa_f1_score(prediction, gt) for gt in ground_truths)

            task_scores.append(score)

        avg = sum(task_scores) / len(task_scores) * 100.0  # percentage
        scores[task_name] = round(avg, 2)
        print(f"  {task_name}: {avg:.2f} ({len(task_scores)} samples)")

    if scores:
        overall = sum(scores.values()) / len(scores)
        scores["average"] = round(overall, 2)
        print(f"\n  Average: {scores['average']:.2f}")

    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score LongBench predictions.")
    parser.add_argument(
        "--pred_dir", required=True,
        help="Directory containing JSONL prediction files.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path. Default: <pred_dir>/scores.json.",
    )
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    if not pred_dir.is_dir():
        parser.error(f"Prediction directory does not exist: {pred_dir}")

    print(f"Scoring predictions in: {pred_dir}")
    scores = score_predictions(pred_dir)

    out_path = args.output if args.output else str(pred_dir / "scores.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nSaved scores to {out_path}")


if __name__ == "__main__":
    main()
