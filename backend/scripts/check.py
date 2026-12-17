"""Command line gate: check two split files before training starts.

Usage:
    python3 backend/scripts/check.py train.csv test.csv
    python3 backend/scripts/check.py train.jsonl test.jsonl --fail-on-leak

Exit code is 0 when clean, 2 with --fail-on-leak when any exact or near
leak is found, which makes the script usable as a CI step.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.core import analyse, guess_keys, load_rows, render_html  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train")
    parser.add_argument("test")
    parser.add_argument("--text", default=None, help="text column name")
    parser.add_argument("--label", default=None, help="label column name")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--json", default=None, help="write JSON report here")
    parser.add_argument("--html", default=None, help="write HTML report here")
    parser.add_argument("--fail-on-leak", action="store_true")
    args = parser.parse_args()

    train = load_rows(Path(args.train).read_text(encoding="utf-8"), args.train)
    test = load_rows(Path(args.test).read_text(encoding="utf-8"), args.test)
    guessed_text, guessed_label = guess_keys(train)
    report = analyse(train, test,
                     text_key=args.text or guessed_text,
                     label_key=args.label or guessed_label,
                     threshold=args.threshold)
    print(f"SplitGuard verdict: {report['verdict']}")
    print(f"Score: {report['score']} / 100, grade {report['grade']}")
    print(f"Train rows: {report['train']['rows']}, test rows: {report['test']['rows']}")
    print(f"Exact leaks: {report['exact_leaks']['count']} "
          f"({report['exact_leaks']['share_of_test']:.1%} of test)")
    print(f"Near leaks at {args.threshold}: {report['near_leaks']['count']} "
          f"({report['near_leaks']['share_of_test']:.1%} of test)")
    print(f"Personal data rows: train {report['personal_data']['train_rows']}, "
          f"test {report['personal_data']['test_rows']}")
    print(f"Label shift, total variation: {report['label_shift']['total_variation']}")
    for item in report["exact_leaks"]["examples"][:5]:
        print(f"  exact, train row {item['train_index']} = test row "
              f"{item['test_index']}: {item['text']}")
    for item in report["near_leaks"]["examples"][:5]:
        print(f"  near {item['similarity']}, train row {item['train_index']} "
              f"~ test row {item['test_index']}: {item['text']}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"JSON report written to {args.json}")
    if args.html:
        Path(args.html).write_text(render_html(report))
        print(f"HTML report written to {args.html}")
    if args.fail_on_leak and report["leaked_test_rows"] > 0:
        print("Failing because leaked test rows were found.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
