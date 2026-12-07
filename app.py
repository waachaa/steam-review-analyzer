"""Gradio front end: Steam Review Analyzer.

Run after the pipeline (ingest -> enrich -> explain -> evaluate):
    python app.py            -> http://127.0.0.1:7860
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import spikes as sp
from config import ALL_LABELS, ASPECT_NAMES, ENRICHED, EVAL, GAMES

NAME2KEY = {v["name"]: k for k, v in GAMES.items()}
_models = {}


def models():
    if not _models:
        from models import AspectClassifier, Embedder
        _models["clf"], _models["emb"] = AspectClassifier(), Embedder()
    return _models["clf"], _models["emb"]


def report(game):
    p = ENRICHED / f"{game}_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


# ---------- tab 1: timeline + spikes ----------
def timeline_fig(game):
    roll, _, gran = sp.timeline(sp.load_hist(game))
    x = pd.to_datetime(roll.date, unit="s")
    fig = go.Figure()
    fig.add_bar(x=x, y=roll.up, name="👍 positive", marker_color="#4C9BE8")
    fig.add_bar(x=x, y=-roll.down, name="👎 negative", marker_color="#E8684A")
    for i, r in enumerate(report(game)):
        w = r["window"]
        start = pd.to_datetime(w["start"], unit="s")
        # short label, alternating top/bottom so adjacent spikes don't overlap
        fig.add_vrect(x0=start, x1=pd.to_datetime(w["end"], unit="s"),
                      fillcolor="#F2C94C", opacity=0.25, line_width=0,
                      annotation_text=start.strftime("%Y-%m-%d"),
                      annotation_position="top left" if i % 2 == 0 else "bottom left")
    fig.update_layout(barmode="relative", height=380, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"{GAMES[game]['name']} - reviews per {gran} (all languages, exact counts)",
                      legend=dict(orientation="h", y=-0.15))
    return fig


def on_game(name):
    g = NAME2KEY[name]
    labels = [r["window"]["label"] for r in report(g)]
    return timeline_fig(g), gr.update(choices=labels, value=labels[-1] if labels else None)


def on_spike(name, label):
    g = NAME2KEY[name]
    r = next((r for r in report(g) if r["window"]["label"] == label), None)
    if r is None:
        return "Run the pipeline first (see README).", None, None, ""
    cols = ALL_LABELS
    bars = go.Figure()
    bars.add_bar(y=cols, x=[r["share_baseline"][c] for c in cols], name="baseline (before)", orientation="h",
                 marker_color="#BDBDBD")
    bars.add_bar(y=cols, x=[r["share_spike"][c] for c in cols], name="spike", orientation="h",
                 marker_color="#E8684A")
    bars.update_layout(barmode="group", height=380, xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10),
                       title="Share of negative reviews mentioning each aspect", legend=dict(orientation="h", y=-0.15))
    who = go.Figure()
    for k, col in [("veteran", "#27AE60"), ("driveby", "#9B51E0")]:
        who.add_bar(x=["baseline", "spike"], y=[r["who_baseline"][k], r["who_spike"][k]], name=k, marker_color=col)
    who.update_layout(barmode="group", height=300, yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10),
                      title="Who is complaining? veterans (≥50 h) vs drive-by (<2 h)")
    md = [f"### {r['summary']}",
          f"Sampled {r['n_sampled_negative']} negative reviews in the spike, {r['n_baseline_negative']} in the baseline. "
          f"Languages: " + ", ".join(f"{k} {v}" for k, v in r["languages"].items())]
    md.append("\n#### Complaint clusters found by the embedding model")
    for i, c in enumerate(r["clusters"], 1):
        md.append(f"**Cluster {i}** - {c['size']} reviews, closest aspect: `{c['top_aspect']}` "
                  f"(mean p={c['top_aspect_p']}) - " + ", ".join(f"{k} {v}" for k, v in c["languages"].items()))
        md += [f"> {' '.join(e.split())}" for e in c["examples"]]
    return "\n\n".join(md[:2]), bars, who, "\n\n".join(md[2:])


# ---------- tab 2: live inference on any review ----------
def analyze(text, name):
    if not text.strip():
        return None, ""
    clf, emb = models()
    p = clf.predict([text])[0]
    fig = go.Figure(go.Bar(x=p, y=ASPECT_NAMES, orientation="h", marker_color="#E8684A"))
    fig.add_vline(x=0.5, line_dash="dash")
    fig.update_layout(height=360, xaxis_range=[0, 1], margin=dict(l=10, r=10, t=30, b=10),
                      title="P(review complains about aspect) - zero-shot NLI")
    g = NAME2KEY[name]
    f = ENRICHED / f"{g}.parquet"
    if not f.exists():
        return fig, ""
    df, E = pd.read_parquet(f), np.load(ENRICHED / f"{g}_emb.npy")
    sims = E @ emb.encode([text])[0]
    top = np.argsort(-sims)[:5]
    near = ["#### Most similar reviews in the dataset (any language)"] + [
        f"> ({sims[i]:.2f}, {df.language[i]}, {'👍' if df.voted_up[i] else '👎'}) {' '.join(df.review[i].split())[:300]}" for i in top]
    return fig, "\n\n".join(near)


def eval_md():
    p = EVAL / "results.md"
    return p.read_text(encoding="utf-8") if p.exists() else "Run `python src/evaluate.py` first."


with gr.Blocks(title="Steam Review Analyzer") as demo:
    gr.Markdown("# Steam Review Analyzer\nWhy did a game's reviews suddenly turn negative? "
                "Multilingual zero-shot analysis with mDeBERTa-v3 (NLI) + multilingual-E5 embeddings.")
    with gr.Tab("Spike explorer"):
        game = gr.Dropdown([v["name"] for v in GAMES.values()], value="MapleStory", label="Game")
        tl = gr.Plot()
        spike = gr.Dropdown(label="Spike")
        summary = gr.Markdown()
        with gr.Row():
            bars, who = gr.Plot(), gr.Plot()
        clus = gr.Markdown()
        game.change(on_game, game, [tl, spike])
        spike.change(on_spike, [game, spike], [summary, bars, who, clus])
        demo.load(on_game, game, [tl, spike])
    with gr.Tab("Analyze a review"):
        g2 = gr.Dropdown([v["name"] for v in GAMES.values()], value="Wuthering Waves", label="Find similar reviews in")
        txt = gr.Textbox(lines=4, label="Paste any review (any language)",
                         value="terimakasih atas launchernya <3")
        btn = gr.Button("Analyze", variant="primary")
        out_fig, out_md = gr.Plot(), gr.Markdown()
        btn.click(analyze, [txt, g2], [out_fig, out_md])
    with gr.Tab("Evaluation"):
        gr.Markdown(eval_md())

if __name__ == "__main__":
    try:
        demo.launch(theme=gr.themes.Soft())   # Gradio 6+
    except TypeError:
        demo.launch()                         # Gradio 4/5
