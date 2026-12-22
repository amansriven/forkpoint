"""Compare diag.sh's variants of run C with the full run's A_inv and C.

    python3 weekend/diag_compare.py --baseline results-21015797 --results results-diag

Only the standard library, and Python 3.6 syntax, so it also runs with the
login node's system python3.
"""

import argparse
import json
from pathlib import Path


def load(path):
    out = {}
    with open(str(path)) as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r["token_ids"]
    return out


def differ(a, b):
    return sorted(i for i in set(a) & set(b) if a[i] != b[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="the full run's results folder")
    ap.add_argument("--results", required=True, help="diag.sh's results folder")
    args = ap.parse_args()
    base = Path(args.baseline)
    ref, full_c = load(base / "A_inv.jsonl"), load(base / "C.jsonl")
    c_bad = set(differ(full_c, ref))
    print("Full run: C vs A_inv, %d of %d differ" % (len(c_bad), len(ref)))
    print()
    print("%-10s %7s %10s %12s %12s  %s" % ("variant", "tokens", "vs A_inv", "vs full C",
                                           "of C's %d" % len(c_bad), "ids that differ from A_inv"))
    for path in sorted(Path(args.results).glob("*.jsonl")):
        run = load(path)
        bad = differ(run, ref)
        print("%-10s %7d %10d %12d %12d  %s" % (
            path.stem, sum(len(t) for t in run.values()), len(bad),
            len(differ(run, full_c)), len(c_bad & set(bad)), bad[:40]))


if __name__ == "__main__":
    main()
