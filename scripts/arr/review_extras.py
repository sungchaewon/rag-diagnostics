"""Additional analyses requested in the ARR reviews, at the fixed operating point.

All parts reuse the five-seed 5-fold OOF predictions of train_router.oof_two_stage (the
paper's fixed configuration) and need no API calls. Router correctness is averaged over
seeds per question before query-level paired bootstrap; exact McNemar tests are per seed.

  A. Router vs every uniform action (e.g. both V2 and V3 on Dense NQ, where they tie).
  B. Router vs the unknown-only gate (same selector), and where the gain comes from:
     questions whose baseline abstained vs questions with a non-empty baseline answer.
  C. Harm types: harmed answers that become abstentions vs wrong non-empty answers,
     for the router and each uniform repair.
  D. Single-stage ablation: one classifier over all best-action labels, same folds.
  E. Gate-label diagnostic: share of positive gate labels for which an executable repair
     (retrieval, V2, V3) actually fixes EM, vs F1-only or V1-only improvements.
  F. (optional, --eval_features/--eval_log) Cross-dataset transfer with paired tests
     against the target's strongest uniform repair.

Usage (from the repo root):
    python scripts/arr/review_extras.py --features outputs/arr/nq_router_features_dense.csv \
        --log outputs/arr/nq_repair_1500_dense.json --fixed_thr 0.3 --out_dir outputs/arr/review_extras/dense_nq \
        [--eval_features outputs/arr/tqa_router_features_dense.csv --eval_log outputs/arr/tqa_repair_1500_dense.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_router as trmod  # noqa: E402
from extract_router_features import UNK, norm  # noqa: E402
from learning_curve import fast_bootstrap_ci  # noqa: E402
from reviewer_defense import exact_mcnemar  # noqa: E402
from router_common import load_action_scores  # noqa: E402

EXECUTABLE = ["retrieval_repair", "generation_repair_v2", "generation_repair_v3"]


def load_records(path):
    raw = json.loads(Path(path).read_text())
    rows = raw["results"] if isinstance(raw, dict) and "results" in raw else raw
    return {str(r["id"]): r for r in rows}


def correct_vec(decisions, scores, qids):
    return np.array([scores[q][decisions.get(q, "baseline") if decisions.get(q, "baseline") in scores[q] else "baseline"]["em"]
                     for q in qids], dtype=float)


def compare(name, router_vecs, other_vecs, n_boot):
    """Paired comparison of seed-averaged correctness; `other_vecs` is one vector or one per seed."""
    other_vecs = other_vecs if isinstance(other_vecs, list) else [other_vecs] * len(router_vecs)
    d, lo, hi = fast_bootstrap_ci(np.mean(router_vecs, axis=0) - np.mean(other_vecs, axis=0), n_boot)
    ps = [exact_mcnemar(r, o)["p"] for r, o in zip(router_vecs, other_vecs)]
    return {"comparison": name, "gain_pp": 100 * d, "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi,
            "mcnemar_p_max": max(ps), "mcnemar_p_median": float(np.median(ps))}


def transitions(decisions, scores, records, qids):
    """Fixed / harmed counts, with harms split by the type of the new answer."""
    out = {"fixed": 0, "harmed": 0, "harmed_to_abstention": 0, "harmed_to_wrong_answer": 0, "repaired": 0}
    for q in qids:
        a = decisions.get(q, "baseline")
        if a == "baseline" or a not in scores[q]:
            continue
        out["repaired"] += 1
        base, new = scores[q]["baseline"]["em"], scores[q][a]["em"]
        if new > base:
            out["fixed"] += 1
        elif new < base:
            out["harmed"] += 1
            abstained = norm(records[q][a]["pred"]) in UNK
            out["harmed_to_abstention" if abstained else "harmed_to_wrong_answer"] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fixed_hw", type=float, default=5.0)
    ap.add_argument("--fixed_thr", type=float, required=True, help="paper operating threshold (.4 BM25 NQ, .3 otherwise)")
    ap.add_argument("--model", default="logreg", choices=["logreg", "gbt"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--eval_features")
    ap.add_argument("--eval_log")
    args = ap.parse_args()

    df, id_col = trmod.load_features(args.features)
    trmod.configure_features(df, use_diag=False)
    scores = load_action_scores(args.log)
    records = load_records(args.log)
    df = df[df[id_col].astype(str).isin(scores)].reset_index(drop=True)
    qids = df[id_col].astype(str).tolist()
    n = len(qids)
    seeds = [int(x) for x in args.seeds.split(",")]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    actions = sorted({a for q in qids for a in scores[q]} - {"baseline"})
    uniform_vec = {a: np.array([scores[q][a]["em"] for q in qids], dtype=float) for a in actions}
    best = max(actions, key=lambda a: uniform_vec[a].mean())
    unknown = dict(zip(df[id_col].astype(str), df["is_unknown"].astype(int)))

    router_dec, router_vecs, unk_dec, unk_vecs, one_vecs = [], [], [], [], []
    for seed in seeds:
        gate_p, sel_p = trmod.oof_two_stage(df, id_col, args.model, harm_weight=args.fixed_hw, seed=seed)
        dec = trmod.two_stage_decide(gate_p, sel_p, args.fixed_thr)
        router_dec.append(dec)
        router_vecs.append(correct_vec(dec, scores, qids))
        ud = {q: (sel_p[q] if unknown[q] == 1 else "baseline") for q in qids}
        unk_dec.append(ud)
        unk_vecs.append(correct_vec(ud, scores, qids))
        one_vecs.append(correct_vec(trmod.oof_one_stage(df, id_col, args.model, seed=seed), scores, qids))
    print(f"n={n}  best uniform: {best} EM {uniform_vec[best].mean():.4f}  "
          f"router EM {np.mean(router_vecs):.4f} (h_w={args.fixed_hw:g}, tau={args.fixed_thr:g})", flush=True)

    # A, B (headline), D: paired comparisons.
    comps = [compare(f"router vs uniform:{a}", router_vecs, uniform_vec[a], args.bootstrap) for a in actions]
    comps.append(compare("router vs unknown-only gate", router_vecs, unk_vecs, args.bootstrap))
    comps.append(compare("unknown-only gate vs best uniform", unk_vecs, uniform_vec[best], args.bootstrap))
    comps.append(compare("two-stage router vs single-stage", router_vecs, one_vecs, args.bootstrap))
    comps = pd.DataFrame(comps)

    # B: decomposition of router - best uniform by baseline abstention.
    mask = np.array([unknown[q] == 1 for q in qids])
    router_mean = np.mean(router_vecs, axis=0)
    unk_mean = np.mean(unk_vecs, axis=0)
    decomp = []
    for label, m in [("baseline abstained", mask), ("baseline answered", ~mask)]:
        decomp.append({"subset": label, "n_questions": int(m.sum()),
                       "router_minus_best_uniform_pp_of_all": 100 * (router_mean[m] - uniform_vec[best][m]).sum() / n,
                       "router_minus_unknown_only_pp_of_all": 100 * (router_mean[m] - unk_mean[m]).sum() / n,
                       "router_correct": float(router_mean[m].sum()), "best_uniform_correct": float(uniform_vec[best][m].sum()),
                       "baseline_correct": float(sum(scores[q]["baseline"]["em"] for q, k in zip(qids, m) if k))})
    decomp = pd.DataFrame(decomp)

    # C: harm types.
    harm_rows = []
    for name, decs in [("router", router_dec), ("unknown-only gate", unk_dec)]:
        t = pd.DataFrame([transitions(d, scores, records, qids) for d in decs]).mean()
        harm_rows.append({"policy": name, **t.to_dict()})
    for a in actions:
        harm_rows.append({"policy": f"uniform:{a}", **transitions({q: a for q in qids}, scores, records, qids)})
    harms = pd.DataFrame(harm_rows)

    # E: gate-label diagnostic.
    pos = df[df["best_action"] != "baseline"]
    em_fix = [any(scores[str(q)][a]["em"] > scores[str(q)]["baseline"]["em"] for a in EXECUTABLE if a in scores[str(q)])
              for q in pos[id_col]]
    label_diag = {"positive_gate_labels": int(len(pos)), "share_with_executable_em_fix": float(np.mean(em_fix)) if len(pos) else float("nan"),
                  "best_action_counts": pos["best_action"].value_counts().to_dict()}

    # F: transfer.
    transfer = None
    if args.eval_features and args.eval_log:
        edf, eid = trmod.load_features(args.eval_features)
        escores = load_action_scores(args.eval_log)
        edf = edf[edf[eid].astype(str).isin(escores)].reset_index(drop=True)
        eq = edf[eid].astype(str).tolist()
        e_actions = sorted({a for q in eq for a in escores[q]} - {"baseline"})
        e_uni = {a: np.array([escores[q][a]["em"] for q in eq], dtype=float) for a in e_actions}
        e_best = max(e_actions, key=lambda a: e_uni[a].mean())
        X = edf[trmod.NUMERIC + trmod.CATEG]
        e_vecs = []
        for seed in seeds:
            gate, sel = trmod.fit_full(df, args.model, harm_weight=args.fixed_hw, seed=seed)
            d = trmod.two_stage_decide(dict(zip(eq, gate.predict_proba(X)[:, 1])), dict(zip(eq, sel.predict(X))), args.fixed_thr)
            e_vecs.append(correct_vec(d, escores, eq))
        transfer = {"target_best_uniform": e_best, "target_best_uniform_em": float(e_uni[e_best].mean()),
                    "routed_em_mean": float(np.mean(e_vecs)), "routed_em_sd": float(np.std([v.mean() for v in e_vecs], ddof=1)),
                    **compare(f"transfer router vs target uniform:{e_best}", e_vecs, e_uni[e_best], args.bootstrap)}

    comps.to_csv(out / "comparisons.csv", index=False)
    decomp.to_csv(out / "abstention_decomposition.csv", index=False)
    harms.to_csv(out / "harm_types.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "n": n, "features": args.features, "log": args.log, "fixed_hw": args.fixed_hw, "fixed_thr": args.fixed_thr,
        "seeds": seeds, "best_uniform": best, "best_uniform_em": float(uniform_vec[best].mean()),
        "router_em": float(np.mean(router_vecs)), "label_diagnostic": label_diag, "transfer": transfer}, indent=2, default=str))

    with pd.option_context("display.width", None, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print("\n== A/B/D. paired comparisons (gain in pp; CI = query-level paired bootstrap) ==")
        print(comps.to_string(index=False))
        print("\n== B. router gain by baseline abstention (contributions sum to the total) ==")
        print(decomp.to_string(index=False))
        print("\n== C. transitions and harm types (router rows: mean over seeds) ==")
        print(harms.to_string(index=False))
        print(f"\n== E. gate labels == {json.dumps(label_diag)}")
        if transfer:
            print(f"\n== F. transfer == {json.dumps(transfer)}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
