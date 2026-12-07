"""Step 4 - evaluate the zero-shot aspect classifier against the labelled set.

Compares the neural model with the keyword baseline on eval/labels.csv (120 reviews,
3 games, 11 Steam language tags). Gold labels are the `labels` column.

Usage:  python src/evaluate.py [--threshold 0.5]  -> eval/results.md, eval/predictions.csv
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

import baseline
from config import ALL_LABELS, ASPECT_NAMES, DEFAULT_THRESHOLD, EVAL


def load_eval():
    lab = pd.read_csv(EVAL / "labels.csv", dtype={"recommendationid": str}, keep_default_na=False)
    lab["gold"] = [[l.strip() for l in str(g).split(";") if l.strip() and l.strip().lower() != "none"]
                   for g in lab["labels"]]
    texts = {}
    p = EVAL / "eval_texts.json"
    if p.exists():
        texts = json.loads(p.read_text(encoding="utf-8"))
    lab["text"] = [texts.get(i, prev) for i, prev in zip(lab.recommendationid, lab.text_preview)]
    lab["full_text"] = lab.recommendationid.isin(texts)
    # Steam's language tag is often wrong (English text tagged 'polish'), so detect script instead
    lab["is_english"] = [len(re.findall(r"[^\x00-\x7F’“”…♥]", t)) < 0.05 * max(len(t), 1) and
                         not re.search(r"\b(o|que|não|jogo|und|die|der|игра)\b", t.lower()) for t in lab.text]
    return lab


def to_matrix(label_lists):
    return np.array([[int(a in ls) for a in ALL_LABELS] for ls in label_lists])


def add_other(pred_aspects: np.ndarray, voted_up) -> np.ndarray:
    other = ((np.asarray(voted_up) == 0) & (pred_aspects.sum(1) == 0)).astype(int)
    return np.column_stack([pred_aspects, other])


def scores(Y, P, mask=None):
    if mask is not None:
        Y, P = Y[mask], P[mask]
    p, r, f, s = precision_recall_fscore_support(Y, P, average=None, zero_division=0)
    mi = precision_recall_fscore_support(Y, P, average="micro", zero_division=0)
    present = s > 0
    return {"per": pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=ALL_LABELS),
            "micro_f1": mi[2], "macro_f1": float(f[present].mean()) if present.any() else 0.0}


def main(threshold, probs=None):
    lab = load_eval()
    Y = to_matrix(lab.gold)
    if probs is None:
        from models import AspectClassifier
        probs = AspectClassifier().predict(lab.text.tolist())
    P_nn = add_other((probs >= threshold).astype(int), lab.voted_up)
    P_kw = add_other(np.array(baseline.predict(lab.text.tolist())), lab.voted_up)

    res = {name: {"all": scores(Y, P), "english": scores(Y, P, lab.is_english.to_numpy()),
                  "non_english": scores(Y, P, ~lab.is_english.to_numpy())}
           for name, P in [("neural", P_nn), ("keyword", P_kw)]}

    sweep = {round(t, 2): scores(Y, add_other((probs >= t).astype(int), lab.voted_up))["micro_f1"]
             for t in np.arange(0.2, 0.91, 0.05)}
    best_t = max(sweep, key=sweep.get)

    lines = ["# Evaluation: zero-shot NLI vs. keyword baseline", "",
             f"{len(lab)} labelled reviews ({lab.is_english.sum()} English, {(~lab.is_english).sum()} non-English); "
             + ("full text for all reviews" if lab.full_text.all() else
                f"full text for {lab.full_text.sum()}, preview text for {(~lab.full_text).sum()}")
             + f". Threshold = {threshold}.", "",
             "| Model | micro-F1 (all) | macro-F1 (all) | micro-F1 English | micro-F1 non-English |",
             "|---|---|---|---|---|"]
    for name in res:
        r = res[name]
        lines.append(f"| {name} | {r['all']['micro_f1']:.3f} | {r['all']['macro_f1']:.3f} | "
                     f"{r['english']['micro_f1']:.3f} | {r['non_english']['micro_f1']:.3f} |")
    lines += ["", "## Per-aspect F1 (all reviews)", "", "| Aspect | support | neural P | neural R | neural F1 | keyword F1 |",
              "|---|---|---|---|---|---|"]
    pn, pk = res["neural"]["all"]["per"], res["keyword"]["all"]["per"]
    for a in ALL_LABELS:
        lines.append(f"| {a} | {int(pn.loc[a, 'support'])} | {pn.loc[a, 'precision']:.2f} | {pn.loc[a, 'recall']:.2f} | "
                     f"{pn.loc[a, 'f1']:.2f} | {pk.loc[a, 'f1']:.2f} |")
    lines += ["", f"Threshold sweep (micro-F1): " + ", ".join(f"{t}: {v:.3f}" for t, v in sweep.items()),
              f"", f"Best threshold on this set: {best_t} (optimistic - tuned on the evaluation data itself)."]
    (EVAL / "results.md").write_text("\n".join(lines), encoding="utf-8")

    out = lab[["idx", "game", "recommendationid", "voted_up", "is_english"]].copy()
    out["gold"] = [";".join(g) for g in lab.gold]
    out["neural"] = [";".join(a for a, v in zip(ALL_LABELS, row) if v) for row in P_nn]
    out["keyword"] = [";".join(a for a, v in zip(ALL_LABELS, row) if v) for row in P_kw]
    for j, a in enumerate(ASPECT_NAMES):
        out[f"p_{a}"] = probs[:, j].round(3)
    out.to_csv(EVAL / "predictions.csv", index=False, encoding="utf-8-sig")
    print("\n".join(lines[:9]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    main(ap.parse_args().threshold)
