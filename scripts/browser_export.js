// FALLBACK ONLY - use if `python src/ingest.py` says Steam did not return review JSON.
// 1. Run `python src/ingest.py --games <game>` once anyway: it still saves the histogram and
//    data/histograms/<game>_windows.json before failing.
// 2. Open https://store.steampowered.com in Chrome, press F12 -> Console.
// 3. Set GAME / APPID / WINDOWS below (paste the contents of <game>_windows.json), then paste this script.
// 4. It downloads <game>.jsonl - move it to data/raw/ and continue with `python src/enrich.py`.
const GAME = "maplestory";
const APPID = 216150;
const PER_WINDOW = 600;
const WINDOWS = /* paste data/histograms/<game>_windows.json here */ [];

(async () => {
  const url = (a, b, c) => `/ajaxappreviews/${APPID}?filter=recent&date_range_type=include&start_date=${a}` +
    `&end_date=${b}&cursor=${encodeURIComponent(c)}&language=all&review_type=all&purchase_type=all` +
    `&filter_offtopic_activity=0&num_per_page=100&playtime_filter_min=0&playtime_filter_max=0&playtime_type=all`;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const lines = [];
  for (const w of WINDOWS) {
    const slices = 8, step = (w.end - w.start) / slices, per = Math.max(1, Math.floor(PER_WINDOW / slices));
    const seen = new Set();
    for (let i = 0; i < slices; i++) {
      const a = Math.floor(w.start + i * step), b = Math.floor(w.start + (i + 1) * step) - 1;
      let cursor = "*", got = 0;
      while (got < per) {
        const j = await (await fetch(url(a, b, cursor))).json();
        const revs = j.reviews || [];
        for (const r of revs) {
          if (seen.has(r.recommendationid)) continue;
          seen.add(r.recommendationid);
          lines.push(JSON.stringify({
            recommendationid: r.recommendationid, game: GAME, window_id: w.id, window_kind: w.kind,
            timestamp_created: r.timestamp_created, voted_up: r.voted_up ? 1 : 0,
            hours_at_review: Math.round((r.author.playtime_at_review || 0) / 6) / 10,
            hours_total: Math.round((r.author.playtime_forever || 0) / 6) / 10,
            language: r.language, review: r.review, votes_up: r.votes_up, votes_funny: r.votes_funny
          }));
        }
        got += revs.length;
        if (!revs.length || !j.cursor || j.cursor === cursor) break;
        cursor = j.cursor;
        await sleep(350);
      }
    }
    console.log(w.id, "done", lines.length);
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "application/jsonl" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `${GAME}.jsonl`; a.click();
})();
