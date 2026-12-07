# Steam Review Analyzer

**Why did a game's Steam reviews suddenly turn negative?**
Steam shows *when* a wave of negative reviews hit, never *why*. This app finds every spike in a
game's review history, reads the reviews in any language, and explains the spike: which
complaints are new compared with the weeks before, whether it is long-time players or drive-by
reviewers, and what the recurring complaints say, with real examples.

CSCI 4052U Machine Learning II - Final Project - Victor Ma (solo)

Games analysed: **MapleStory** (216150), **HELLDIVERS 2** (553850), **Wuthering Waves** (3513350).

**Spike explorer** (Wuthering Waves, 2026-11-09 to 2026-11-15: launcher change):

![Spike explorer](docs/spike_explorer.png)

**Analyze a review** (live zero-shot inference + similar reviews in any language):

![Analyze a review](docs/analyze.png)

**Evaluation tab:**

![Evaluation](docs/evaluation.png)

---

## 1. The problem

Review spikes are how players protest: a policy change, a monetization update or a forced
account link produces thousands of thumbs-down reviews in days. Studios, journalists and players
want the cause. Answering it automatically is hard for traditional methods:

| Difficulty | Example from our data |
|---|---|
| **Multilingual.** Gacha and global titles get a large share of reviews in Chinese, Korean, Russian, Portuguese, Thai... | `啟動器啟動啟動器，我是有病` ("a launcher that launches a launcher") |
| **Sarcasm / inverted sentiment.** The text and the thumb disagree. | `terimakasih atas launchernya <3` ("thanks for the launcher <3"), thumbs **down** |
| **Implicit complaints.** The cause is never named. | `Bring back Spitz` (a fired community manager), `Rehire the community manager` |
| **Positive reviews that complain.** | `BRING BACK CLASSIC MS, BEFORE BB!`, thumbs **up** |
| **Steam's language tag is unreliable.** | English reviews tagged `polish`, `koreana`, `spanish` |

A keyword lexicon (our baseline, `src/baseline.py`) only knows the English words someone thought
to write down. It works well on explicit English complaints (see Section 4), but it mostly fails
on non-English, sarcastic and implicit complaints. The part a neural network solves is
**mapping free text in any language to a fixed set of complaint types without labelled training
data**, plus **grouping complaints by meaning rather than by shared words**.

## 2. Neural network components

### 2.1 Zero-shot aspect classifier: mDeBERTa-v3-base (NLI)
* **Architecture.** A 12-layer Transformer encoder (hidden size 768, 12 attention heads, 250k
  SentencePiece vocabulary, about 280M parameters). DeBERTa's *disentangled attention* computes
  attention from content vectors and relative-position vectors separately, and V3 is pre-trained
  with ELECTRA-style replaced-token detection. A 3-way classification head (entailment / neutral /
  contradiction) sits on the `[CLS]` representation.
* **How the weights were obtained.** Pre-trained by Microsoft on the CC-100 multilingual corpus
  (100 languages), then fine-tuned for natural language inference by M. Laurer on XNLI and
  `multilingual-nli-26lang-2mil7` (about 2.7M NLI pairs in 26 languages). Checkpoint:
  `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`.
* **Zero-shot use (Yin et al., 2019).** Each review is the *premise*. Each complaint aspect is an
  English *hypothesis*, e.g. *"This review complains about a required account, an extra
  launcher, a region lock or anti-cheat."* (all 8 are in `src/config.py`).
  `P(aspect) = softmax(logit_entail, logit_contradict)[entail]`, computed independently per
  aspect, so a review can have several aspects (multi-label). Because the encoder is
  multilingual, a Chinese premise can entail an English hypothesis (cross-lingual transfer).
* **Fine-tuning.** None: the model is used as-is. The aspect taxonomy can change without
  retraining, which is the point of zero-shot. We only choose the decision threshold, and we report
  a threshold sweep in `eval/results.md`.

### 2.2 Review embeddings: multilingual-E5-base
* **Architecture.** XLM-RoBERTa-base encoder (12 layers, 768-d). The sentence vector is the mean of
  the last hidden states over real tokens (attention-mask weighted), then L2-normalised.
* **How the weights were obtained.** Initialised from XLM-R (CC-100). Trained by Microsoft in
  two stages: contrastive pre-training on about 1 billion weakly-supervised multilingual text pairs,
  then supervised fine-tuning on labelled retrieval/similarity data (Wang et al., 2024). Inputs
  use the `query: ` prefix the model was trained with.
* **Use.** Inside each spike, reviews are clustered with HDBSCAN on their embeddings. This finds
  recurring complaints even when they fall outside the aspect taxonomy, and shows the 3 reviews
  nearest each cluster centre. The live demo also uses it for "find similar reviews". No fine-tuning.

### References
* He, Gao, Chen (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* arXiv:2111.09543
* He, Liu, Gao, Chen (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR.
* Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R, CC-100). ACL.
* Conneau et al. (2018). *XNLI: Evaluating Cross-lingual Sentence Representations.* EMNLP.
* Laurer, van Atteveldt, Casas, Welbers (2024). *Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI.* Political Analysis. Model card: huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
* Wang, Yang, Huang, Yang, Majumder, Wei (2024). *Multilingual E5 Text Embeddings: A Technical Report.* arXiv:2402.05672
* Yin, Hay, Roth (2019). *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach.* EMNLP.
* Campello, Moulavi, Sander (2013). *Density-Based Clustering Based on Hierarchical Density Estimates* (HDBSCAN). PAKDD.

## 3. End-to-end pipeline

```
Steam review histogram ──► spikes.py ──► spike + baseline windows
        (exact counts)        robust z-score      │
                                                  ▼
Steam review API ◄──────────────────────── ingest.py  (stratified sample per window)
        │
        ▼  data/raw/<game>.jsonl
enrich.py ── tokenizer ──► input_ids/attention_mask [B,L] ──► mDeBERTa NLI ──► P(aspect) [N,8]
          └─ tokenizer ──► e5 encoder ──► mean-pool ──► L2 norm ──► embedding [N,768]
        │
        ▼  data/enriched/<game>.parquet + _emb.npy
explain.py  aspect share spike vs baseline (lift), veteran/drive-by split, HDBSCAN clusters
        │
        ▼  data/enriched/<game>_report.json
app.py (Gradio)  timeline · spike explanation · live "analyze a review" · evaluation
evaluate.py      neural vs keyword baseline on 120 labelled reviews
```

**Data to tensors.** Steam BBCode is removed (`models.clean`). Text is tokenised with
SentencePiece and truncated to 256 tokens. For NLI, each review is paired with each of the 8
hypotheses, giving N×8 (premise, hypothesis) pairs encoded as one sequence with
`truncation="only_first"` (only the review is cut, never the hypothesis). Batches of 64 run in
fp16 on GPU.
**Tensors back to data.** NLI logits `[B,3]` → 2-way softmax → probability per (review, aspect),
reshaped to `[N,8]` and stored as `p_<aspect>` columns. Embeddings `[N,768]` are saved as
`.npy` in the same row order, so cosine similarity is a dot product.

**Why sample instead of downloading everything?** Helldivers 2 alone has more than 800k reviews. The
histogram endpoint gives *exact* up/down counts for the timeline, so text is only needed to
explain spikes. We sample each spike window and an equally sized quiet window right before it,
spread evenly across the window, and compare the two (the lift). This turns "what do people
complain about" into "what is new in this spike".

**Interfaces.** Each step reads the previous step's files, so steps can be re-run independently.
`models.py` is the only module that touches PyTorch/transformers. Swapping in a different NLI or
embedding checkpoint is a one-line change in `config.py`.

## 4. Evaluation

`eval/labels.csv` holds 120 reviews (40 per game, spike-heavy, 28 non-English, detected from the text itself because Steam's
language tag is unreliable) labelled
with the 8 aspects plus `other` (thumbs-down with no identifiable cause). `src/evaluate.py`
reports precision/recall/F1 per aspect for the neural model and the keyword baseline, split into
English and non-English reviews: see `eval/results.md`. Labels were drafted automatically, then all 120 were reviewed by the author.

### Evaluation: zero-shot NLI vs. keyword baseline

120 labelled reviews (92 English, 28 non-English); full text for all reviews. Threshold = 0.5.

| Model | micro-F1 (all) | macro-F1 (all) | micro-F1 English | micro-F1 non-English |
|---|---|---|---|---|
| neural | 0.270 | 0.238 | 0.268 | 0.276 |
| keyword | 0.560 | 0.509 | 0.639 | 0.271 |

#### Per-aspect F1 (all reviews)

| Aspect | support | neural P | neural R | neural F1 | keyword F1 |
|---|---|---|---|---|---|
| monetization | 14 | 0.10 | 0.21 | 0.13 | 0.76 |
| publisher_trust | 24 | 0.27 | 0.62 | 0.38 | 0.59 |
| platform_requirements | 20 | 0.38 | 0.75 | 0.51 | 0.62 |
| technical | 18 | 0.23 | 0.28 | 0.25 | 0.58 |
| balance | 10 | 0.21 | 0.70 | 0.32 | 0.78 |
| grind_progression | 6 | 0.07 | 0.50 | 0.12 | 0.53 |
| game_design | 20 | 0.15 | 0.20 | 0.17 | 0.38 |
| localization | 1 | 0.10 | 1.00 | 0.18 | 0.00 |
| other | 7 | 0.06 | 0.14 | 0.08 | 0.35 |

Threshold sweep (micro-F1): 0.2: 0.257, 0.25: 0.260, 0.3: 0.258, 0.35: 0.254, 0.4: 0.258, 0.45: 0.263, 0.5: 0.270, 0.55: 0.272, 0.6: 0.254, 0.65: 0.270, 0.7: 0.282, 0.75: 0.287, 0.8: 0.265, 0.85: 0.276, 0.9: 0.274

Best threshold on this set: 0.75 (optimistic - tuned on the evaluation data itself).

### Findings
* **Overall, the zero-shot neural classifier loses to the keyword baseline** (micro-F1 0.270 vs
  0.560). On English reviews the keywords win clearly (0.639 vs 0.268). On non-English reviews
  the two roughly tie (neural 0.276 vs keyword 0.271): the keywords find almost nothing there,
  and the neural model is not accurate enough to take advantage. The main cause we found is
  calibration: this mDeBERTa NLI checkpoint gives 30-50% entailment for almost every aspect on
  almost every review, so its predictions barely separate the aspects and the threshold sweep is
  flat (0.25-0.29 micro-F1 between 0.2 and 0.9). We checked that this is not a pipeline bug
  (tokenizer, fp16 vs fp32, padding, weight loading and a second transformers version all give
  the same logits). Rewording the hypotheses and trying another zero-shot checkpoint
  (bge-m3-zeroshot-v2.0) helped somewhat, but only when tuned on this same evaluation set, so we
  kept the original model, hypotheses and threshold and report those results.
* **Spike explanations (sanity check against known events):**
  * *Wuthering Waves, 2026-11-09 to 2026-11-15*: **correct.** Driven by `platform_requirements`
    (67% of complaints vs 49% before). The top embedding clusters, in English and in Chinese, are
    about the forced launcher and having to re-download the game.
  * *HELLDIVERS 2, May 2024 (PSN account requirement)*: **wrong.** The report says "no single
    aspect stands out". The sampled data does contain the cause: 42% of spike negatives mention
    PSN/Sony/account vs 13% in the baseline. The classifier's uniform probabilities hide it.
  * *MapleStory, March 2023*: **partly wrong.** Expected `publisher_trust`. The report ranks
    `game_design` first (+11 points) and `publisher_trust` second (+6 points).
* **What worked better than the classifier:** the multilingual-E5 embeddings. The clustering
  groups the same complaint across languages, and "find similar reviews" matches the sarcastic
  Indonesian "thanks for the launcher <3" to launcher complaints in Spanish, Russian, English and
  German, even though the classifier gives that review almost no probability for any aspect.

## 5. Setup and run (local GPU)

Tested target: Windows 11, Python 3.12, NVIDIA RTX 5070 (12 GB VRAM). Both models together need
under 3 GB VRAM in fp16. Without a GPU the code also runs on CPU, but slower.

```bat
cd steam-review-analyzer
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python src\ingest.py        :: histograms, spikes, review samples, eval texts (~10-20 min)
python src\enrich.py        :: both neural networks over all reviews
python src\explain.py       :: spike reports
python src\evaluate.py      :: eval/results.md
python app.py               :: http://127.0.0.1:7860
```
or simply `run_all.bat`.

**Version pins (Windows Smart App Control).** `requirements.txt` pins `pandas==3.1.1` and
`transformers<5.25` on purpose. On the development machine, Smart App Control blocks the native
DLLs in the pandas 3.1.2 wheel, and transformers 5.25+ requires the `kernels` package, which is
also blocked. Do not upgrade these. If you see *"An Application Control policy has blocked this
file"*, install an older version of that package. Use `python src\ingest.py --per-window 300` for a faster run.

**If ingest is blocked.** Steam moved review JSON to `/ajaxappreviews/`. If Python requests get
redirected, run `scripts/browser_export.js` in the browser console on store.steampowered.com
(instructions at the top of the file) and put the downloaded `.jsonl` into `data/raw/`.

## 6. Limitations
* The zero-shot classifier is poorly calibrated on Steam reviews: most aspects get 30-50%
  probability on most reviews, so it is beaten by a keyword list on English text and only ties
  it on non-English text (Section 4). Fine-tuning on labelled reviews would probably be needed
  to beat the keywords, which we did not do.
* Zero-shot hypotheses are hand-written. Wording affects recall, especially for `game_design`,
  which is broad. We did not tune them on the evaluation set, to avoid optimistic results.
* Because of the calibration problem, spike explanations can miss a real cause (HELLDIVERS 2,
  May 2024) or rank it second (MapleStory, March 2023). Read the clusters and examples, not only
  the top aspect.
* Sampling caps each window, so shares are estimates with a few percentage points of sampling error.
* Histogram rollups are monthly for older data, so old spikes are located to the month. The last
  30 days are daily.
* All evaluation labels were reviewed by a single annotator (the author), so there is no
  inter-annotator agreement measure, and borderline cases (sarcasm, jokes) are one person's judgement.
* 120 labelled reviews is a small evaluation set, so per-aspect F1 for rare aspects (`localization`) is noisy.
