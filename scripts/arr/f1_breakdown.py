"""Split token F1 into precision and recall per action (reviewer request).

Token F1 can rise because an answer gets shorter (precision) or because it covers more of
the gold span (recall). For each action this reports, over all questions:
EM, F1, precision, recall (taken against the gold answer that maximizes F1, as compute_f1
does), mean answer length in tokens, and abstention rate.

It also looks at "F1-only" changes, i.e. questions where an action raises F1 over the
baseline without changing EM, and reports how much of that rise is precision vs recall.

No API calls. Usage (from the repo root):
    python scripts/arr/f1_breakdown.py --log outputs/arr/nq_repair_1500_v5.json --out outputs/arr/f1_breakdown/bm25_nq.csv
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval.metrics import normalize_answer  # noqa: E402
from extract_router_features import UNK, norm  # noqa: E402
from router_common import KNOWN_ACTIONS  # noqa: E402


def prf(pred, gold):
    p_tok, g_tok = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p_tok or not g_tok:
        same = float(p_tok == g_tok)
        return same, same, same
    common = sum((Counter(p_tok) & Counter(g_tok)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    p, r = common / len(p_tok), common / len(g_tok)
    return 2 * p * r / (p + r), p, r


def best_prf(pred, golds):
    return max((prf(pred, g) for g in golds), key=lambda t: t[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = json.loads(Path(args.log).read_text())
    rows = raw["results"] if isinstance(raw, dict) and "results" in raw else raw
    actions = [a for a in KNOWN_ACTIONS if any(isinstance(r.get(a), dict) and "pred" in r[a] for r in rows)]

    per = {a: [] for a in actions}
    for r in rows:
        golds = r.get("golden_answers", r.get("gold_answers", []))
        if not golds:
            continue
        for a in actions:
            v = r.get(a)
            if not isinstance(v, dict) or "pred" not in v:
                continue
            pred = str(v["pred"])
            f1, p, rc = best_prf(pred, golds)
            per[a].append({"id": str(r["id"]), "em": float(v.get("em", 0)), "f1": f1, "p": p, "r": rc,
                           "len": len(normalize_answer(pred).split()), "abstain": norm(pred) in UNK})

    frames = {a: pd.DataFrame(v).set_index("id") for a, v in per.items()}
    base = frames["baseline"]
    table = []
    for a, d in frames.items():
        row = {"action": a, "n": len(d), "em": d["em"].mean(), "f1": d["f1"].mean(), "precision": d["p"].mean(),
               "recall": d["r"].mean(), "mean_len": d["len"].mean(), "abstain_rate": d["abstain"].mean()}
        if a != "baseline":
            j = d.join(base, rsuffix="_b", how="inner")
            only = j[(j["f1"] > j["f1_b"] + 1e-9) & (j["em"] == j["em_b"])]
            row.update({"f1_only_gains": len(only),
                        "f1_only_d_precision": (only["p"] - only["p_b"]).mean() if len(only) else np.nan,
                        "f1_only_d_recall": (only["r"] - only["r_b"]).mean() if len(only) else np.nan,
                        "f1_only_share_precision_led": float(((only["p"] - only["p_b"]) > (only["r"] - only["r_b"])).mean()) if len(only) else np.nan})
        table.append(row)
    res = pd.DataFrame(table)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    with pd.option_context("display.width", None, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
