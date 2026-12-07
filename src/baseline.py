"""The 'traditional' approach we compare against: an English keyword lexicon.

This is what you'd build without neural networks. It fails on non-English reviews,
sarcasm ("thanks for the launcher <3"), slang and implicit complaints ("Bring back Spitz").
"""
from config import ASPECT_NAMES

LEXICON = {
    "monetization": ["pay2win", "pay to win", "p2w", "microtransaction", "mtx", "cash grab", "cash shop",
                     "gacha", "pity", "50/50", "price", "expensive", "money", "spend", "battle pass", "monetiz"],
    "publisher_trust": ["greed", "greedy", "scam", "lie", "lying", "company", "publisher", "nexon", "sony",
                        "arrowhead", "kuro", "don't care", "trash company", "community manager"],
    "platform_requirements": ["psn", "playstation network", "account link", "launcher", "region lock",
                              "anti cheat", "anti-cheat", "anticheat", "drm"],
    "technical": ["crash", "bug", "server", "lag", "fps", "performance", "disconnect", "black screen",
                  "error", "download", "redownload", "login", "optimiz"],
    "balance": ["nerf", "buff", "balance", "power creep", "powercreep", "one-shot", "one shot", "broken class", "busted"],
    "grind_progression": ["grind", "time-gated", "time gated", "rng", "dailies", "daily quest", "progression",
                          "respect your time"],
    "game_design": ["boring", "repetitive", "content", "not what it used to", "bring back", "lack of",
                    "gameplay loop", "story", "copy of", "design"],
    "localization": ["translation", "localization", "subtitle", "language support", "no portuguese", "english dub"],
}


def predict(texts):
    """Returns a 0/1 matrix [N, n_aspects] in ASPECT_NAMES order."""
    out = []
    for t in texts:
        t = (t or "").lower()
        out.append([int(any(k in t for k in LEXICON[a])) for a in ASPECT_NAMES])
    return out
