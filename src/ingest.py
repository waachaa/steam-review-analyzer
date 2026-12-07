"""Step 1 - data ingestion.

For each game:
  1. download the review histogram (exact counts over time) and detect negative spikes;
  2. for every spike window and its baseline window, sample up to --per-window reviews spread
     evenly across the window (so a 30-day spike is not just its last afternoon);
  3. fetch the full text of the labelled evaluation reviews (eval/labels.csv).

Usage:  python src/ingest.py                 # all games
        python src/ingest.py --games maplestory --per-window 800
"""
import argparse
import json
import time

import pandas as pd
from tqdm import tqdm

import spikes as sp
import steam
from config import EVAL, GAMES, HIST, RAW


def sample_window(appid, w: sp.Window, quota: int, slices: int = 8, sleep=0.35):
    """Spread `quota` reviews across `slices` equal sub-windows of w."""
    out, step = {}, (w.end - w.start) / slices
    per_slice = max(1, quota // slices)
    for i in range(slices):
        a, b = int(w.start + i * step), int(w.start + (i + 1) * step) - 1
        cursor, got = "*", 0
        while got < per_slice:
            j = steam.review_page(appid, a, b, cursor=cursor, per_page=min(100, per_slice - got))
            revs = j.get("reviews") or []
            for r in revs:
                out[r["recommendationid"]] = r
            got += len(revs)
            nxt = j.get("cursor")
            if not revs or not nxt or nxt == cursor:
                break
            cursor = nxt
            time.sleep(sleep)
        time.sleep(sleep)
    return list(out.values())


def slim(r, game, w: sp.Window):
    a = r.get("author", {})
    return {
        "recommendationid": r["recommendationid"], "game": game,
        "window_id": w.id, "window_kind": w.kind,
        "timestamp_created": r["timestamp_created"], "voted_up": int(bool(r["voted_up"])),
        "hours_at_review": round((a.get("playtime_at_review") or 0) / 60, 1),
        "hours_total": round((a.get("playtime_forever") or 0) / 60, 1),
        "language": r.get("language", ""), "review": r.get("review", ""),
        "votes_up": r.get("votes_up", 0), "votes_funny": r.get("votes_funny", 0),
    }


def ingest_game(game, per_window):
    appid = GAMES[game]["appid"]
    hist = steam.histogram(appid)
    (HIST / f"{game}.json").write_text(json.dumps(hist))
    windows = sp.find_windows(hist)
    sp.save_windows(game, windows)
    print(f"[{game}] {sum(w.kind == 'spike' for w in windows)} spikes:",
          ", ".join(f"{w.label} (-{w.down}, z={w.z})" for w in windows if w.kind == "spike"))
    rows = []
    for w in tqdm(windows, desc=game):
        for r in sample_window(appid, w, per_window):
            rows.append(slim(r, game, w))
    with open(RAW / f"{game}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{game}] saved {len(rows)} reviews")


def fetch_eval_texts():
    """Full text of the labelled reviews: query a 3-second window around each review's timestamp."""
    lab = pd.read_csv(EVAL / "labels.csv", dtype={"recommendationid": str})
    out = {}
    for _, row in tqdm(lab.iterrows(), total=len(lab), desc="eval texts"):
        appid, ts = GAMES[row.game]["appid"], int(row.timestamp_created)
        j = steam.review_page(appid, ts - 1, ts + 1, per_page=100)
        for r in j.get("reviews") or []:
            if r["recommendationid"] == row.recommendationid:
                out[row.recommendationid] = r["review"]
        time.sleep(0.3)
    (EVAL / "eval_texts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"full text found for {len(out)}/{len(lab)} labelled reviews")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    ap.add_argument("--per-window", type=int, default=600)
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    for g in a.games:
        ingest_game(g, a.per_window)
    if not a.skip_eval:
        fetch_eval_texts()
