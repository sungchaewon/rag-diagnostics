"""Do generation repairs harm correct answers because they see only the top 5 passages?

The baseline answers from 10 retrieved passages; generation repairs (V1-V3) re-answer from
the top 5 baseline passages. If the reduced context drives harm, harm on baseline-correct
questions should concentrate where the gold passage was ranked 6-10 (present for the
baseline, dropped for the repair).

For each generation repair this reports, by the gold passage's baseline rank
(1-5 / 6-10 / >10 or not found):
  baseline-correct questions: count, harmed count, harm rate
  baseline-wrong questions:   count, fixed count, fix rate

Gold rank uses the original question and the same retriever and corpus as the baseline
(the ranking of retrieval_recall.py). No API calls.

Usage (from the repo root):
    python scripts/arr/context_confound.py --retriever bm25 --corpus data/corpus/nq_passage_corpus_1500.jsonl \
        --samples outputs/cikm/nq_1500/results.json --log outputs/arr/nq_repair_1500_v5.json \
        --out outputs/arr/context_confound/bm25_nq.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_recall import load_rows, make_ranker, norm_text  # noqa: E402

GEN = ["generation_repair", "generation_repair_v2", "generation_repair_v3"]


def bucket(rank):
    if rank is None or rank > 10:
        return ">10 / not found"
    return "1-5" if rank <= 5 else "6-10"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever", choices=["bm25", "dense"], required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--samples", required=True, help="JSON with id, question, golden_passage")
    ap.add_argument("--log", required=True, help="repair log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["RAG_CORPUS_PATH"] = args.corpus

    samples = {str(r["id"]): r for r in load_rows(args.samples)}
    log = [r for r in load_rows(args.log) if str(r["id"]) in samples]
    passages, rank = make_ranker(args.retriever)
    index_of = {}
    for i, p in enumerate(passages):
        index_of.setdefault(norm_text(p), i)

    rows = []
    for r in log:
        s = samples[str(r["id"])]
        gold = index_of.get(norm_text(s.get("golden_passage", "")))
        g_rank = None
        if gold is not None:
            g_rank = int(np.where(rank(s["question"]) == gold)[0][0]) + 1
        base = float(r["baseline"]["em"])
        for a in GEN:
            if isinstance(r.get(a), dict) and "em" in r[a]:
                rows.append({"id": str(r["id"]), "action": a, "bucket": bucket(g_rank),
                             "baseline_em": base, "action_em": float(r[a]["em"])})
    df = pd.DataFrame(rows)

    out = []
    for (a, b), g in df.groupby(["action", "bucket"]):
        corr, wrong = g[g["baseline_em"] == 1], g[g["baseline_em"] == 0]
        out.append({"action": a, "gold_rank": b,
                    "baseline_correct_n": len(corr), "harmed": int((corr["action_em"] == 0).sum()),
                    "harm_rate": float((corr["action_em"] == 0).mean()) if len(corr) else np.nan,
                    "baseline_wrong_n": len(wrong), "fixed": int((wrong["action_em"] == 1).sum()),
                    "fix_rate": float((wrong["action_em"] == 1).mean()) if len(wrong) else np.nan})
    res = pd.DataFrame(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    with pd.option_context("display.width", None, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
