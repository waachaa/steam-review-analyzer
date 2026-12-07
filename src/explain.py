"""Step 3 - explain each spike.

For a spike window vs. its baseline window (thumbs-down reviews only):
  * aspect share  = fraction of negative reviews whose P(aspect) >= threshold
  * lift          = share in spike - share in baseline  (what is NEW in the spike)
  * who           = share of veterans (>=50 h at review) vs drive-by reviewers (<2 h)
  * clusters      = HDBSCAN over e5 embeddings -> recurring complaints the taxonomy may miss,
                    each shown with the 3 reviews closest to its centroid (any language)

Usage:  python src/explain.py [--games ...]   -> data/enriched/<game>_report.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

import spikes as sp
from config import ASPECT_NAMES, DEFAULT_THRESHOLD, DRIVEBY_HOURS, ENRICHED, GAMES, VETERAN_HOURS


def load(game):
    df = pd.read_parquet(ENRICHED / f"{game}.parquet")
    emb = np.load(ENRICHED / f"{game}_emb.npy")
    return df, emb


def label_rows(df, thr=DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Boolean aspect matrix (+ 'other' for negatives with no aspect)."""
    L = pd.DataFrame({a: df[f"p_{a}"] >= thr for a in ASPECT_NAMES}, index=df.index)
    L["other"] = (df.voted_up == 0) & ~L.any(axis=1)
    return L


def who(neg: pd.DataFrame) -> dict:
    n = max(len(neg), 1)
    return {"veteran": round(float((neg.hours_at_review >= VETERAN_HOURS).sum() / n), 3),
            "driveby": round(float((neg.hours_at_review < DRIVEBY_HOURS).sum() / n), 3)}


def clusters(texts, emb, langs, probs, max_clusters=5):
    if len(texts) < 20:
        return []
    mcs = max(6, len(texts) // 25)
    lab = HDBSCAN(min_cluster_size=mcs, metric="euclidean", copy=True).fit_predict(emb)  # unit vectors: euclid ~ cosine
    out = []
    for c in [c for c in np.unique(lab) if c >= 0]:
        idx = np.where(lab == c)[0]
        cen = emb[idx].mean(0)
        order = idx[np.argsort(-(emb[idx] @ cen))]
        mean_p = probs[idx].mean(0)
        out.append({
            "size": int(len(idx)),
            "top_aspect": ASPECT_NAMES[int(mean_p.argmax())],
            "top_aspect_p": round(float(mean_p.max()), 3),
            "languages": pd.Series(langs[idx]).value_counts().head(4).to_dict(),
            "examples": [texts[i][:400] for i in order[:3]],
        })
    return sorted(out, key=lambda d: -d["size"])[:max_clusters]


def explain_game(game, thr=DEFAULT_THRESHOLD):
    df, emb = load(game)
    L = label_rows(df, thr)
    windows = sp.load_windows(game)
    probs_all = df[[f"p_{a}" for a in ASPECT_NAMES]].to_numpy()
    report = []
    for s in [w for w in windows if w.kind == "spike"]:
        sm = (df.window_id == s.id) & (df.voted_up == 0)
        bm = (df.window_id == f"base-{s.id}") & (df.voted_up == 0)
        cols = ASPECT_NAMES + ["other"]
        share_s = L[sm][cols].mean() if sm.any() else pd.Series(0.0, index=cols)
        share_b = L[bm][cols].mean() if bm.any() else pd.Series(0.0, index=cols)
        lift = (share_s - share_b).sort_values(ascending=False)
        idx = np.where(sm)[0]
        top = [a for a in lift.index if a != "other" and lift[a] > 0.05][:3]
        w_s, w_b = who(df[sm]), who(df[bm])
        summary = (f"{s.down:,} negative reviews ({s.label}, z={s.z}). "
                   + ("Driven by " + ", ".join(f"{a} ({share_s[a]:.0%} of complaints vs {share_b[a]:.0%} before)"
                                               for a in top) + ". " if top else
                      "No single aspect stands out vs. the baseline. ")
                   + f"Veterans (≥{VETERAN_HOURS:.0f} h): {w_s['veteran']:.0%} (baseline {w_b['veteran']:.0%}); "
                   + f"drive-by (<{DRIVEBY_HOURS:.0f} h): {w_s['driveby']:.0%} (baseline {w_b['driveby']:.0%}).")
        report.append({
            "window": s.__dict__ | {"label": s.label},
            "n_sampled_negative": int(sm.sum()), "n_baseline_negative": int(bm.sum()),
            "share_spike": share_s.round(3).to_dict(), "share_baseline": share_b.round(3).to_dict(),
            "lift": lift.round(3).to_dict(), "who_spike": w_s, "who_baseline": w_b,
            "languages": df[sm].language.value_counts().head(6).to_dict(),
            "clusters": clusters(df.review.to_numpy()[idx], emb[idx], df.language.to_numpy()[idx],
                                 probs_all[idx]),
            "summary": summary,
        })
    (ENRICHED / f"{game}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    for r in report:
        print(f"[{game}] {r['summary']}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    a = ap.parse_args()
    for g in a.games:
        explain_game(g, a.threshold)
