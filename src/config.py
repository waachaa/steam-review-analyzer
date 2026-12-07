"""Project-wide configuration: games, aspect taxonomy, model names, paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"            # one JSONL of reviews per game
HIST = DATA / "histograms"    # Steam review histograms (exact up/down counts over time)
ENRICHED = DATA / "enriched"  # reviews + aspect probabilities (parquet) + embeddings (npy)
EVAL = ROOT / "eval"
for p in (RAW, HIST, ENRICHED):
    p.mkdir(parents=True, exist_ok=True)

GAMES = {
    "maplestory":      {"appid": 216150,  "name": "MapleStory"},
    "helldivers2":     {"appid": 553850,  "name": "HELLDIVERS 2"},
    "wuthering_waves": {"appid": 3513350, "name": "Wuthering Waves"},
}

# Complaint aspects. Each aspect is turned into an NLI *hypothesis*; the review is the *premise*.
# Hypotheses are in English on purpose: the NLI model is cross-lingual, so a Chinese premise
# can entail an English hypothesis (zero-shot cross-lingual transfer).
ASPECTS = {
    "monetization":          "This review complains about prices, microtransactions, gacha rates or pay-to-win.",
    "publisher_trust":       "This review attacks the developer or publisher for being greedy, dishonest or ignoring players.",
    "platform_requirements": "This review complains about a required account, an extra launcher, a region lock or anti-cheat.",
    "technical":             "This review complains about crashes, bugs, servers, lag, performance or downloads.",
    "balance":               "This review complains about nerfs, weapon or class balance, difficulty or power creep.",
    "grind_progression":     "This review complains that progression is grindy, time-gated or too random.",
    "game_design":           "This review complains that the gameplay, content or design is bad or has gotten worse.",
    "localization":          "This review complains about missing language support or bad translation.",
}
ASPECT_NAMES = list(ASPECTS)
# "other" is not classified directly: a thumbs-down review where no aspect passes the threshold.
ALL_LABELS = ASPECT_NAMES + ["other"]

EMBED_MODEL = "intfloat/multilingual-e5-base"                       # Wang et al., 2024
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"  # He et al., 2021 (DeBERTaV3) + XNLI/multilingual NLI
DEFAULT_THRESHOLD = 0.5
MAX_TOKENS = 256

# Hours played at review time: separates long-time players from drive-by reviewers.
VETERAN_HOURS = 50.0
DRIVEBY_HOURS = 2.0
