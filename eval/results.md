# Evaluation: zero-shot NLI vs. keyword baseline

120 labelled reviews (92 English, 28 non-English); full text for all reviews. Threshold = 0.5.

| Model | micro-F1 (all) | macro-F1 (all) | micro-F1 English | micro-F1 non-English |
|---|---|---|---|---|
| neural | 0.270 | 0.238 | 0.268 | 0.276 |
| keyword | 0.560 | 0.509 | 0.639 | 0.271 |

## Per-aspect F1 (all reviews)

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