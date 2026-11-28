"""Compare the learned gate with confidence-based gates (log-probability, P(True)).

Inputs: router features, the repair log, and the JSONL written by collect_confidence.py.
Every gate below uses the router's own out-of-fold selector predictions (fixed h_w,
same folds and seeds as oof_two_stage), so only the decision *whether* to repair differs.

  matched   confidence gate admits the k lowest-confidence questions, where k is the
            number of repairs the learned gate makes at the paper's operating point
  cv        confidence gate whose admission fraction is chosen on the training folds
            (maximizing routed EM) and applied to the held-out fold
  augmented the learned router with the confidence signals added as gate/selector features

Also reports how well each signal separates correct from incorrect baseline answers (AUROC).

Usage (from the repo root):
    python scripts/arr/confidence_gate.py --features outputs/arr/tqa_router_features.csv \
        --log outputs/arr/triviaqa_repair_1500_v5.json --confidence outputs/arr/confidence/bm25_tqa.jsonl \
        --fixed_thr 0.3 --out_dir outputs/arr/confidence_gate/bm25_tqa
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_router as trmod  # noqa: E402
from review_extras import compare, correct_vec  # noqa: E402
from router_common import load_action_scores  # noqa: E402

SIGNALS = ["p_true", "logprob_mean"]
FRACTIONS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
CURVE_BUDGETS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def admit_lowest(conf, sel_p, qids, k):
    order = np.argsort(np.array([conf[q] for q in qids]), kind="stable")
    admitted = set(np.asarray(qids, dtype=object)[order[:k]])
    return {q: (sel_p[q] if q in admitted else "baseline") for q in qids}


def cv_gate(df, id_col, conf, sel_p, scores, seed):
    """Choose the admission fraction on training folds, apply its threshold to the held-out fold."""
    qids = df[id_col].astype(str).values
    y = (df["best_action"] != "baseline").astype(int).values
    c = np.array([conf[q] for q in qids])
    dec = {}
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(qids, y):
        best = None
        for frac in FRACTIONS:
            thr = np.quantile(c[tr], frac)
            em = np.mean([scores[q][sel_p[q]]["em"] if c[i] <= thr else scores[q]["baseline"]["em"]
                          for i, q in zip(tr, qids[tr])])
            if best is None or em > best[0]:
                best = (em, thr)
        for i in te:
            q = qids[i]
            dec[q] = sel_p[q] if c[i] <= best[1] else "baseline"
    return dec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--confidence", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fixed_hw", type=float, default=5.0)
    ap.add_argument("--fixed_thr", type=float, required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--bootstrap", type=int, default=20000)
    args = ap.parse_args()

    df, id_col = trmod.load_features(args.features)
    trmod.configure_features(df, use_diag=False)
    scores = load_action_scores(args.log)
    conf_df = pd.DataFrame([json.loads(line) for line in Path(args.confidence).read_text().splitlines() if line.strip()])
    conf_df["id"] = conf_df["id"].astype(str)
    df[id_col] = df[id_col].astype(str)
    df = df[df[id_col].isin(scores) & df[id_col].isin(conf_df["id"])].reset_index(drop=True)
    df = df.merge(conf_df[["id", "answer_match"] + SIGNALS].rename(columns={"id": id_col}), on=id_col, how="left")
    for s in SIGNALS:
        df[s] = df[s].fillna(df[s].median())
    qids = df[id_col].tolist()
    n = len(qids)
    seeds = [int(x) for x in args.seeds.split(",")]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    actions = sorted({a for q in qids for a in scores[q]} - {"baseline"})
    uni = {a: np.array([scores[q][a]["em"] for q in qids], dtype=float) for a in actions}
    best = max(actions, key=lambda a: uni[a].mean())
    base_correct = np.array([scores[q]["baseline"]["em"] for q in qids])
    auroc = {s: float(roc_auc_score(base_correct, df[s])) for s in SIGNALS}

    vecs = {"router": []}
    vecs.update({f"{s} gate, matched budget": [] for s in SIGNALS})
    vecs.update({f"{s} gate, CV threshold": [] for s in SIGNALS})
    rates = {k: [] for k in vecs}
    curve = {}  # (budget, policy) -> per-seed correctness vectors
    for seed in seeds:
        gate_p, sel_p = trmod.oof_two_stage(df, id_col, "logreg", harm_weight=args.fixed_hw, seed=seed)
        dec = trmod.two_stage_decide(gate_p, sel_p, args.fixed_thr)
        # Budget sweep: admit the top-k questions by each gate's ranking, same selector.
        rankings = {"router gate": {q: -gate_p[q] for q in qids}}
        rankings.update({f"{s} gate": dict(zip(qids, df[s])) for s in SIGNALS})
        for frac in CURVE_BUDGETS:
            k = int(round(frac * n))
            for name, conf in rankings.items():
                curve.setdefault((frac, name), []).append(correct_vec(admit_lowest(conf, sel_p, qids, k), scores, qids))
        k = sum(a != "baseline" for a in dec.values())
        runs = {"router": dec}
        for s in SIGNALS:
            conf = dict(zip(qids, df[s]))
            runs[f"{s} gate, matched budget"] = admit_lowest(conf, sel_p, qids, k)
            runs[f"{s} gate, CV threshold"] = cv_gate(df, id_col, conf, sel_p, scores, seed)
        for name, d in runs.items():
            vecs[name].append(correct_vec(d, scores, qids))
            rates[name].append(np.mean([a != "baseline" for a in d.values()]))

    # Router with confidence signals as extra features (same folds, h_w and tau).
    trmod.NUMERIC.extend(SIGNALS)
    aug, aug_rates = [], []
    for seed in seeds:
        gate_p, sel_p = trmod.oof_two_stage(df, id_col, "logreg", harm_weight=args.fixed_hw, seed=seed)
        d = trmod.two_stage_decide(gate_p, sel_p, args.fixed_thr)
        aug.append(correct_vec(d, scores, qids))
        aug_rates.append(np.mean([a != "baseline" for a in d.values()]))
    vecs["router + confidence features"] = aug
    rates["router + confidence features"] = aug_rates

    rows = []
    for name, v in vecs.items():
        row = {"policy": name, "em": float(np.mean(v)), "repair_rate": float(np.nanmean(rates[name]))}
        vb = compare("vs best uniform", v, uni[best], args.bootstrap)
        row.update({"vs_uniform_pp": vb["gain_pp"], "vs_uniform_ci": (round(vb["ci_lo_pp"], 2), round(vb["ci_hi_pp"], 2)),
                    "vs_uniform_p_max": vb["mcnemar_p_max"]})
        if name != "router":
            vr = compare("router vs this", vecs["router"], v, args.bootstrap)
            row.update({"router_minus_this_pp": vr["gain_pp"], "router_minus_this_ci": (round(vr["ci_lo_pp"], 2), round(vr["ci_hi_pp"], 2)),
                        "router_minus_this_p_max": vr["mcnemar_p_max"]})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "confidence_gate.csv", index=False)

    crow = []
    for frac in CURVE_BUDGETS:
        r = curve[(frac, "router gate")]
        row = {"budget": frac, "router_gate_em": float(np.mean(r))}
        for s in SIGNALS:
            c = compare("router vs conf", r, curve[(frac, f"{s} gate")], args.bootstrap)
            row.update({f"{s}_gate_em": float(np.mean(curve[(frac, f"{s} gate")])),
                        f"router_minus_{s}_pp": c["gain_pp"], f"router_minus_{s}_ci": (round(c["ci_lo_pp"], 2), round(c["ci_hi_pp"], 2))})
        crow.append(row)
    curve_df = pd.DataFrame(crow)
    curve_df.to_csv(out / "budget_curve.csv", index=False)
    summary = {"n": n, "best_uniform": best, "best_uniform_em": float(uni[best].mean()),
               "answer_match_rate": float(df["answer_match"].mean()), "auroc_baseline_correct": auroc,
               "fixed_hw": args.fixed_hw, "fixed_thr": args.fixed_thr, "seeds": seeds}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", None, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print(f"n={n}  best uniform {best} EM {uni[best].mean():.4f}  regenerated-answer match {df['answer_match'].mean():.1%}")
        print(f"AUROC for baseline correctness: {json.dumps({k: round(v, 3) for k, v in auroc.items()})}")
        print(res.to_string(index=False))
        print("\n== budget sweep (same selector; gates differ only in which questions they admit) ==")
        print(curve_df.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
