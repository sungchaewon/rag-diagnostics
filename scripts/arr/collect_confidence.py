"""Collect standard confidence signals for each baseline answer (selective-prediction baselines).

Per question, with the baseline's own top-10 contexts (same retriever and corpus):

  logprob   regenerate the baseline answer with the exact baseline prompt
            (src.generation.gpt4omini.generate_answer) at temperature 0 via Chat
            Completions with logprobs; record mean / min token logprob and whether the
            regenerated answer matches the logged baseline answer after normalization.
  p_true    ask whether the logged baseline answer is correct given the question and
            contexts, and read P(True) from the first-token top logprobs
            (normalized over True/False), following Kadavath et al. (2022).

Two calls per question; results are appended to a JSONL file and resumed by id.

Usage (from the repo root; needs OPENAI_API_KEY):
    python scripts/arr/collect_confidence.py --log outputs/arr/triviaqa_repair_1500_v5.json --retriever bm25 \
        --corpus data/corpus/triviaqa_passage_corpus_1500_short_v4.jsonl --out outputs/arr/confidence/bm25_tqa.jsonl
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODEL = "gpt-4o-mini"
_WAIT_RE = re.compile(r"try again in ([\d.]+)\s*s", re.IGNORECASE)

# Identical to src.generation.gpt4omini.generate_answer (including its indentation).
BASELINE_PROMPT = """Answer the question using only the provided context.

    Rules:
    - Give the shortest possible answer span.
    - Do not write a full sentence.
    - If the context contains the answer, copy it as directly as possible.
    - Only say "I don't know" if the context truly does not contain the answer.
    - Return only the minimal answer span.
    - Do not include extra names, explanations, or surrounding details.

    Question: {question}

    Context:
    {context}

    Answer:"""

P_TRUE_PROMPT = """Question: {question}

Context:
{context}

Proposed answer: {answer}

Is the proposed answer correct? Answer with True or False only.
Answer:"""


def load_rows(path):
    raw = json.loads(Path(path).read_text())
    return raw["results"] if isinstance(raw, dict) and "results" in raw else raw


def make_retriever(name):
    if name == "bm25":
        from src.retrieval.bm25_baseline import retrieve_bm25
        return retrieve_bm25
    from src.retrieval.dense_baseline import retrieve_dense
    return retrieve_dense


def call(client, **kwargs):
    import openai
    for attempt in range(1, 501):
        try:
            return client.chat.completions.create(model=MODEL, temperature=0, logprobs=True, **kwargs)
        except openai.RateLimitError as e:
            m = _WAIT_RE.search(str(e))
            time.sleep(float(m.group(1)) + 1.0 if m else min(30 * attempt, 300))
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError):
            time.sleep(min(10 * attempt, 120))
    raise RuntimeError("too many retries")


def score(client, rec, context):
    from eval.metrics import normalize_answer
    q, logged = rec["question"], str(rec["baseline"]["pred"])
    r1 = call(client, messages=[{"role": "user", "content": BASELINE_PROMPT.format(question=q, context=context)}])
    regen = (r1.choices[0].message.content or "").strip()
    lps = [t.logprob for t in (r1.choices[0].logprobs.content or [])]
    r2 = call(client, messages=[{"role": "user", "content": P_TRUE_PROMPT.format(question=q, context=context, answer=logged)}],
              max_tokens=1, top_logprobs=10)
    first = (r2.choices[0].logprobs.content or [None])[0]
    p = {"true": 0.0, "false": 0.0}
    for t in (first.top_logprobs if first else []):
        key = t.token.strip().lower()
        if key in p:
            p[key] += math.exp(t.logprob)
    p_true = p["true"] / (p["true"] + p["false"]) if p["true"] + p["false"] > 0 else float("nan")
    return {"id": str(rec["id"]), "regenerated": regen, "answer_match": normalize_answer(regen) == normalize_answer(logged),
            "logprob_mean": sum(lps) / len(lps) if lps else float("nan"), "logprob_min": min(lps) if lps else float("nan"),
            "n_tokens": len(lps), "p_true": p_true, "p_true_mass": p["true"] + p["false"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="repair log (ids, questions, logged baseline answers)")
    ap.add_argument("--retriever", choices=["bm25", "dense"], required=True)
    ap.add_argument("--corpus", required=True, help="corpus JSONL used by the baseline (sets RAG_CORPUS_PATH)")
    ap.add_argument("--out", required=True, help="JSONL output; existing ids are skipped")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N questions (for a trial run)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    os.environ["RAG_CORPUS_PATH"] = args.corpus

    rows = load_rows(args.log)[: args.limit]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    todo = [r for r in rows if str(r["id"]) not in done]
    print(f"{len(rows)} questions, {len(done)} done, {len(todo)} to score ({2 * len(todo)} API calls)", flush=True)
    if args.dry_run or not todo:
        return

    retrieve = make_retriever(args.retriever)
    contexts = {}
    for i, r in enumerate(todo, 1):  # retrieval is local; keep it single-threaded
        contexts[str(r["id"])] = "\n\n".join(str(c) for c in retrieve(r["question"], top_k=10))
        if i % 500 == 0:
            print(f"  retrieved {i}/{len(todo)}", flush=True)

    from src.generation.gpt4omini import client
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score, client, r, contexts[str(r["id"])]) for r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"  scored {i}/{len(todo)}", flush=True)

    scored = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    match = sum(r["answer_match"] for r in scored) / len(scored)
    print(f"done: {len(scored)} rows; regenerated answer matches logged baseline for {match:.1%}")


if __name__ == "__main__":
    main()
