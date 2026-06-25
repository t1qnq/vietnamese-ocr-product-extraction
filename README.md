# Vietnamese OCR + Product-Name Extraction — The 2nd URA Hackathon 2026

A single, self-contained Kaggle notebook that solves the URA Hackathon 2026 task: given a
product image, **(1)** read every line of Vietnamese text on it (OCR) and **(2)** extract the
canonical **product name**. This repository is my own re-development of the full solution —
`final_pipeline.ipynb` runs end to end: it trains, cross-validates, and emits a
competition-valid `submission.csv` in one reproducible pass, reaching a **0.6953 composite**
score (`0.6·F1 + 0.4·(1−CER)`).

> 📄 **For the full write-up** — problem analysis, data analysis, pipeline choices with their
> trade-offs, results, and next steps — see **[PROJECT.md](PROJECT.md)**.

## The task & scoring

Each test image is scored on two outputs at once, combined with fixed competition weights:

```
score = 0.6 · F1(product_name) + 0.4 · (1 − CER(ocr_text))
```

- **Product F1** — case-insensitive token-set F1 between predicted and ground-truth product
  name. Both-empty → 1.0; exactly one empty → 0.0.
- **CER** — character error rate (Levenshtein / `len(gt)`, clamped to 1.0) on the full OCR
  transcription. OCR text is capped at **500 characters** (`MAX_OCR_LEN`) before scoring.

The exact metric is re-implemented in the notebook (`token_f1`, `cer`, `composite`) so every
local estimate matches the leaderboard formula.

## Pipeline overview

```
image
  │
  ├─ §2  OCR engine ── fine-tuned VietOCR (vgg_transformer) + CRAFT text detector
  │                    (diacritic-preserving Vietnamese transcription)
  │
  ├─ §3  Empty-Gate ── logistic regression on OCR features; zeroes out textless images
  │                    when P(textless) ≥ 0.60
  │
  └─ §4  FusedProductHead ── product-name extractor
          ├─ §4a  Hybrid/Ensemble  : lookup → dictionary → fuzzy → LightGBM (evidence overrides)
          ├─ §4b  ContextGate v2    : context-signal scoring (price/measurement/packaging vs
          │                           news/company), news hard-block + rescue
          └─ §4c  Canonicalization  : alias / typo normalization via the product-alias map
  │
  ├─ §5  Cross-validation ── 5-fold GroupKFold (leak-free, trustworthy estimate)
  ├─ §6  Final fit on ALL labels → test inference
  └─ §7  Build & validate submission.csv (AC-1..AC-7 schema checks)
```

The notebook brings together two stages that are usually built and tuned separately — a
diacritic-preserving **OCR stage** and a **product-extraction stage** — and integrates them
behind one `FusedProductHead`: the Ensemble generates a candidate, **ContextGate v2 only ever
vetoes** news/company false-positives to empty (it never overrides a valid candidate), and
canonicalization cleans the final label. This veto-not-override design is what keeps precision
high without sacrificing recall on genuine products.

## Key design decisions

- **Veto-only context gate.** ContextGate v2 can suppress a candidate it believes is a news
  headline or company name, but it cannot invent or swap a product. This makes the gate a
  safe, monotonic precision filter.
- **Multi-tier extraction with fallback.** Cheap, high-precision tiers (exact lookup,
  dictionary) run first; fuzzy matching and a LightGBM ranker only handle what the earlier
  tiers cannot, with evidence-based overrides.
- **GroupKFold, not random KFold.** Splitting by group prevents near-duplicate images of the
  same product from leaking across folds, so the local composite tracks the leaderboard.
- **One toggle for speed.** `RUN_OCR_FROM_SCRATCH = False` loads precomputed OCR parquet for
  fast iteration; set it `True` to fine-tune VietOCR from the raw images end-to-end.

## Running it

The notebook is built for Kaggle and auto-discovers the competition mount:

1. Attach the competition dataset (`train_labels.csv`, `test.csv`, `sample_submission.csv`).
2. (Optional) Attach the precomputed OCR parquet for fast runs, or set
   `RUN_OCR_FROM_SCRATCH = True` to fine-tune VietOCR from scratch.
3. Run all cells. The final cell writes and validates `submission.csv`.

Config lives in one block at the top (`§0`): metric weights, `EMPTY_GATE_THR`, `N_FOLDS`,
the run-mode toggle, and data-path auto-detection — no other cell needs editing.

## Repository layout

```
final_pipeline.ipynb   # the complete unified pipeline (run top to bottom)
README.md
```
