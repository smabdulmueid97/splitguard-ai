"""Run the small ferry review example in examples/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "scripts"))

import check  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["check.py", str(ROOT / "examples" / "train.csv"),
                str(ROOT / "examples" / "test.csv")]
    raise SystemExit(check.main())
