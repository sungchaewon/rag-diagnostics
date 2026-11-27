"""Retrieval quality of the controlled collections: is the answer-bearing passage retrieved?

For each question the gold passage (the sample's `golden_passage`, matched to the corpus
by whitespace/case-normalized text, as in bm25_baseline.get_bm25_rank_info) is ranked
against the whole collection. Reports hit@1/5/10 and MRR@10 for

  original   the question as asked (what the baseline sees, top 10)
  rewrite    the retrieval-repair rewritten query (from --repair_log)
  merged     the list retrieval repair actually answers from: rewritten and original
             top-10 lists interleaved, deduplicated, first 10 (retrieval_repair.mix_ctx)

No API calls; the dense retriever needs the E5 model (cached embeddings are reused).

Usage (from the repo root):
    python scripts/arr/retrieval_recall.py --retriever bm25 --corpus data/corpus/nq_passage_corpus_1500.jsonl \
        --samples <diagnosis json with id/question/golden_passage> --repair_log outputs/arr/nq_repair_1500_v5.json \
        --out outputs/arr/retrieval_recall/bm25_nq.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_rows(path):
    raw = json.loads(Path(path).read_text())
    return raw["results"] if isinstance(raw, dict) and "results" in raw else raw


def norm_text(t):
    return " ".join(str(t).lower().split())


def mix_ctx(a, b, k):
    """Same interleave-and-dedupe rule as src/repairs/retrieval_repair.mix_ctx."""
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for lst in (a, b):
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
        if len(out) >= k:
            break
    return out[:k]


def make_ranker(retriever):
    """Returns (passages, rank(query) -> passage indices sorted by score)."""
    if retriever == "bm25":
        import src.retrieval.bm25_baseline as bm
        bm._load_corpus()
        return bm._passages, lambda q: np.argsort(-np.asarray(bm._bm25.get_scores(q.lower().split())), kind="stable")
    import src.retrieval.dense_baseline as db
    db._load_corpus()
    model = db._load_model()

    def rank(q):
        emb = model.encode([f"query: {q}"], normalize_embeddings=True, convert_to_numpy=True)[0]
        return np.argsort(-(db._embeddings @ emb), kind="stable")
    return db._passages, rank


def summarize(ranks, k_list=(1, 5, 10)):
    r = np.asarray(ranks, dtype=float)  # 1-based rank, inf if absent
    out = {f"hit@{k}": float(np.mean(r <= k)) for k in k_list}
    out["mrr@10"] = float(np.mean(np.where(r <= 10, 1.0 / r, 0.0)))
    out["n"] = int(len(r))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever", choices=["bm25", "dense"], required=True)
    ap.add_argument("--corpus", required=True, help="corpus JSONL (sets RAG_CORPUS_PATH)")
    ap.add_argument("--samples", required=True, help="JSON with id, question and golden_passage per question")
    ap.add_argument("--repair_log", help="repair log; restricts to its ids and supplies rewritten queries")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["RAG_CORPUS_PATH"] = args.corpus

    samples = {str(r["id"]): r for r in load_rows(args.samples)}
    rewritten = {}
    if args.repair_log:
        for r in load_rows(args.repair_log):
            rq = (r.get("retrieval_repair") or {}).get("rewritten_query")
            rewritten[str(r["id"])] = rq
        ids = [i for i in rewritten if i in samples]
    else:
        ids = list(samples)
    missing = len(rewritten) - len(ids) if args.repair_log else 0

    passages, rank = make_ranker(args.retriever)
    index_of = {}
    for i, p in enumerate(passages):
        index_of.setdefault(norm_text(p), i)

    res = {"original": [], "rewrite": [], "merged": []}
    no_gold = 0
    for qid in ids:
        s = samples[qid]
        gold = index_of.get(norm_text(s.get("golden_passage", "")))
        if gold is None:
            no_gold += 1
            continue
        order = rank(s["question"])
        orig_rank = int(np.where(order == gold)[0][0]) + 1
        res["original"].append(orig_rank)
        rq = rewritten.get(qid)
        if rq:
            order2 = rank(rq)
            res["rewrite"].append(int(np.where(order2 == gold)[0][0]) + 1)
            merged = mix_ctx(list(order2[:10]), list(order[:10]), 10)
            res["merged"].append(merged.index(gold) + 1 if gold in merged else float("inf"))

    summary = {"retriever": args.retriever, "corpus": args.corpus, "samples": args.samples,
               "repair_log": args.repair_log, "questions": len(ids), "ids_missing_from_samples": missing,
               "gold_passage_not_in_corpus": no_gold,
               **{k: summarize(v) for k, v in res.items() if v}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
