"""Step 2 - run both neural networks over every ingested review.

Writes data/enriched/<game>.parquet (review + one probability column per aspect)
and data/enriched/<game>_emb.npy (768-d embeddings, same row order).

Usage:  python src/enrich.py [--games maplestory ...]
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import ASPECT_NAMES, ENRICHED, GAMES, RAW
from models import AspectClassifier, Embedder


def load_raw(game) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(RAW / f"{game}.jsonl", encoding="utf-8")]
    df = pd.DataFrame(rows)
    df = df[df.review.str.strip().str.len() >= 3].drop_duplicates(["recommendationid", "window_id"])
    return df.reset_index(drop=True)


def main(games):
    emb, clf = Embedder(), AspectClassifier()
    for g in games:
        df = load_raw(g)
        print(f"[{g}] {len(df)} reviews")
        texts = df.review.tolist()
        np.save(ENRICHED / f"{g}_emb.npy", emb.encode(texts))
        P = clf.predict(texts)
        for j, a in enumerate(ASPECT_NAMES):
            df[f"p_{a}"] = P[:, j]
        df.to_parquet(ENRICHED / f"{g}.parquet", index=False)
        print(f"[{g}] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    main(ap.parse_args().games)
