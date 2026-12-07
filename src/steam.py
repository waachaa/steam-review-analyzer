"""Thin client for Steam's public review endpoints.

Steam now serves review JSON from /ajaxappreviews/<appid> (the older /appreviews/<appid>?json=1
redirects to the store front page). We try the new endpoint first and fall back to the old one.
"""
import time
import requests

BASE = "https://store.steampowered.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}
COOKIES = {"birthtime": "568022401", "wants_mature_content": "1", "Steam_Language": "english"}

_session = requests.Session()
_session.headers.update(HEADERS)
_session.cookies.update(COOKIES)


class SteamBlocked(RuntimeError):
    pass


def _get_json(url, params, retries=4):
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=30, allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(5 * (attempt + 1))   # transient network hiccup: back off and retry
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (301, 302, 303, 307, 308):
            return None  # endpoint redirected to the store page -> not usable
        r.raise_for_status()
        try:
            return r.json()
        except ValueError:
            return None
    raise SteamBlocked(f"rate-limited or unreachable: {url}")


def review_page(appid, start_ts, end_ts, cursor="*", per_page=100):
    """One page of reviews created in [start_ts, end_ts] (unix seconds), newest first."""
    params = {
        "filter": "recent", "date_range_type": "include",
        "start_date": int(start_ts), "end_date": int(end_ts), "cursor": cursor,
        "language": "all", "review_type": "all", "purchase_type": "all",
        "filter_offtopic_activity": 0, "num_per_page": per_page,
        "playtime_filter_min": 0, "playtime_filter_max": 0, "playtime_type": "all",
        "json": 1,
    }
    for path in (f"/ajaxappreviews/{appid}", f"/appreviews/{appid}"):
        j = _get_json(BASE + path, params)
        if j and j.get("success") == 1:
            return j
    raise SteamBlocked(
        "Steam did not return review JSON. Use scripts/browser_export.js in your browser instead "
        "(see README, 'If ingest is blocked').")


def histogram(appid):
    """Exact up/down counts over the game's lifetime (monthly or weekly rollups + last ~30 days daily)."""
    url = f"{BASE}/appreviewhistogram/{appid}"
    j = _get_json(url, {"l": "english", "review_score_preference": 0})
    if not j or j.get("success") != 1:
        raise SteamBlocked("histogram endpoint unavailable")
    return j["results"]
