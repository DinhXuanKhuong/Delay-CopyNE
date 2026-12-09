"""Usage: python tools/refresh_gt_audit.py --run OLD_RUN --output NEW_OUTPUT"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copyne_runner.posthoc import refresh_gt_audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("GT audit:", refresh_gt_audit(args.run, args.output))
