"""Turn Steam's review histogram into a timeline and find negative-review spikes.

The histogram gives EXACT up/down counts per period (all languages), so the timeline is not
affected by sampling. Spike detection is a robust z-score of the thumbs-down count against the
trailing median, so one huge month does not hide the next one.
"""
import json
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from config import HIST

DAY = 86400


@dataclass
class Window:
    id: str
    kind: str          # "spike" or "baseline"
    granularity: str   # "month" | "week" | "day"
    start: int         # unix seconds, inclusive
    end: int           # unix seconds, exclusive
    down: int = 0
    up: int = 0
    z: float = 0.0
    baseline_of: str = ""

    @property
    def label(self):
        s = pd.to_datetime(self.start, unit="s").strftime("%Y-%m-%d")
        e = pd.to_datetime(self.end - 1, unit="s").strftime("%Y-%m-%d")
        return s if s == e else f"{s} to {e}"


def timeline(hist: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (rollup_df, daily_recent_df, rollup_type). Columns: date (ts), up, down, neg_share."""
    def to_df(rows):
        df = pd.DataFrame(rows or [], columns=["date", "recommendations_up", "recommendations_down"])
        df = df.rename(columns={"recommendations_up": "up", "recommendations_down": "down"})
        df["date"] = df["date"].astype(int)
        df["neg_share"] = df["down"] / (df["up"] + df["down"]).clip(lower=1)
        return df.sort_values("date").reset_index(drop=True)
    return to_df(hist.get("rollups")), to_df(hist.get("recent")), hist.get("rollup_type", "month")


def robust_z(x: np.ndarray, lookback: int) -> np.ndarray:
    z = np.zeros(len(x))
    for i in range(len(x)):
        past = x[max(0, i - lookback):i]
        if len(past) < 3:
            continue
        med = np.median(past)
        mad = np.median(np.abs(past - med))
        z[i] = (x[i] - med) / (1.4826 * mad + max(5.0, 0.1 * med))
    return z


def _period_end(ts: int, gran: str) -> int:
    t = pd.to_datetime(ts, unit="s")
    nxt = {"month": t + pd.offsets.MonthBegin(1), "week": t + pd.Timedelta(days=7),
           "day": t + pd.Timedelta(days=1)}[gran]
    return int(nxt.timestamp())


def detect(df: pd.DataFrame, gran: str, z_min=3.0, min_down=20, min_share=0.35, top_k=4,
           lookback=None) -> list[Window]:
    if df.empty:
        return []
    lookback = lookback or {"month": 6, "week": 8, "day": 10}[gran]
    z = robust_z(df["down"].to_numpy(float), lookback)
    df = df.assign(z=z)
    cand = df[(df.z >= z_min) & (df.down >= min_down) & (df.neg_share >= min_share)]
    cand = cand.sort_values("z", ascending=False).head(top_k)
    out = []
    for _, r in cand.iterrows():
        start = int(r.date)
        out.append(Window(id=f"{gran}-{pd.to_datetime(start, unit='s'):%Y%m%d}", kind="spike",
                          granularity=gran, start=start, end=_period_end(start, gran),
                          down=int(r.down), up=int(r.up), z=round(float(r.z), 2)))
    return out


def baselines(spikes: list[Window]) -> list[Window]:
    """For each spike, a quiet comparison window right before it (2 periods, or 7 days for daily)."""
    out = []
    for s in spikes:
        length = s.end - s.start
        span = 7 * DAY if s.granularity == "day" else 2 * length
        gap = DAY if s.granularity == "day" else 0
        end = s.start - gap
        # a baseline must be quiet: slide it back so it never overlaps an earlier spike
        while hit := [o for o in spikes if o is not s and o.start < end and o.end > end - span]:
            end = min(o.start for o in hit) - gap
        out.append(Window(id=f"base-{s.id}", kind="baseline", granularity=s.granularity,
                          start=end - span, end=end, baseline_of=s.id))
    return out


def find_windows(hist: dict, **kw) -> list[Window]:
    roll, daily, gran = timeline(hist)
    spikes = detect(roll, gran, **kw) + detect(daily, "day", min_down=15, top_k=2)
    # drop daily spikes already inside a detected rollup spike
    rollup_spikes = [s for s in spikes if s.granularity != "day"]
    spikes = [s for s in spikes if s.granularity != "day" or
              not any(r.start <= s.start < r.end for r in rollup_spikes)]
    spikes.sort(key=lambda w: w.start)
    return spikes + baselines(spikes)


def save_windows(game: str, windows: list[Window]):
    (HIST / f"{game}_windows.json").write_text(json.dumps([asdict(w) for w in windows], indent=2))


def load_windows(game: str) -> list[Window]:
    p = HIST / f"{game}_windows.json"
    return [Window(**w) for w in json.loads(p.read_text())] if p.exists() else []


def load_hist(game: str) -> dict:
    return json.loads((HIST / f"{game}.json").read_text())
