"""Print the evaluations of wm_bench.py runs: python wmshow.py "runs/P*/log.jsonl" [--wide]."""

import glob
import json
import sys

COLS = [("tf15", "test_tf_15"), ("tf16", "test_tf_16"), ("tf17", "test_tf_17"), ("tf24", "test_tf_24"),
        ("tf42", "test_tf_42"), ("win42", "test_win_42"), ("copy42", "copy_42"), ("trn15", "train_tf_15"),
        ("ro15", "ro_abs_15"), ("ro42abs", "ro_abs_42"), ("ro42win", "ro_win_42"), ("rocopy", "ro_copy_42")]

for path in sorted(glob.glob(sys.argv[1])):
    rows = [json.loads(line) for line in open(path)]
    ev = [r for r in rows if r["kind"] == "eval"]
    tr = {r["step"]: r for r in rows if r["kind"] == "train"}
    print(f"\n{path}")
    print(f"{'step':>5} {'trainTF':>8} " + " ".join(f"{c:>8}" for c, _ in COLS))
    for r in ev:
        t = tr.get(r["step"], {})
        print(f"{r['step']:>5} {t.get('tf_mse', float('nan')):8.4f} "
              + " ".join(f"{r.get(k, float('nan')):8.4f}" for _, k in COLS))
