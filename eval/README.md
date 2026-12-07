# Evaluation labels (eval/labels.csv)

Each row is one Steam review (120 total, 40 per game). Labels were drafted automatically, then
all 120 were reviewed by the author.

* `labels` - complaint aspects (semicolon-separated). Empty = no complaint.
  Allowed: monetization, publisher_trust, platform_requirements, technical, balance,
  grind_progression, game_design, localization, other
* `note` - reason for the label, or a translation. Rows starting with **CHECK** were the
  borderline cases (11 rows), reviewed with extra care.
* `text_preview` - shortened text ("..." = cut). `review_url` opens the full review on Steam.

`python src/evaluate.py` scores the neural model and the keyword baseline against `labels`
and writes `eval/results.md` and `eval/predictions.csv`.
