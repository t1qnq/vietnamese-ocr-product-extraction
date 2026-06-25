# URA Hackathon 2026 — Vietnamese OCR + Product-Name Extraction

A detailed write-up of the full project: problem analysis, data analysis, the choices behind
each pipeline component (with the alternatives that were tried and rejected), the final
architecture, results (**composite = 0.6953**), and where I would take it next.

The runnable artifact is [`final_pipeline.ipynb`](final_pipeline.ipynb); this document is the
reasoning behind it.

---

## 1. Problem analysis

### The task
Given a product image (e-commerce / social-media thumbnails, mostly dairy and canned-food),
predict two fields:

- **`ocr_text`** — every line of visible Vietnamese text on the image (full transcription, not
  just the salient line).
- **`product_name`** — the canonical product name shown, or empty if there is no product.

### The scoring metric
Both outputs are scored at once, with fixed competition weights:

```
score = 0.6 · F1(product_name) + 0.4 · (1 − CER(ocr_text))
```

- **Product F1** — case-insensitive token-set F1. Both-empty → 1.0; exactly one empty → 0.0.
- **CER** — character error rate, `Levenshtein / len(gt)` clamped to 1.0, on the full OCR text.
- OCR text is **capped at 500 characters** before scoring (`MAX_OCR_LEN`).

The metric is re-implemented in the notebook (`token_f1`, `cer`, `composite`) so every local
estimate matches the leaderboard exactly.

### What makes it hard (task subtleties)
1. **Most images have no product.** ~59% of training images have an empty `product_name`, so
   the model must decide *whether* a product exists before deciding *which* one — false
   positives are as costly as wrong guesses.
2. **It is a Key-Information-Extraction task, not pure OCR.** Each image stacks several text
   layers (product name, price, promo, watermark, user handle, news overlay). OCR reads all of
   them; the product head must isolate the one that is a product.
3. **Vietnamese diacritics break exact matching.** OCR routinely corrupts tone marks
   (e.g. `Buông → Buöng`, `Hạ → Hα`), so exact string match fails and fuzzy/char-level methods
   are required.
4. **News/company distractors.** The text often contains headlines or company names that look
   like products ("BREAKING NEWS", media outlet names) and must be vetoed.
5. **Train vs test naming convention differs.** Training labels use domestic Vietnamese naming
   (`Đồ Hộp Hạ Long`) while the leaderboard rewards commercial/brand naming
   (`Ha Long Canfoco`) — over-fitting to train naming measurably *hurts* the leaderboard.

---

## 2. Data analysis

### Dataset
| Set | Images | Labeled |
|-----|-------:|---------|
| Train | 4,892 | yes |
| Test  | 2,006 | no (submission target) |

- **~42%** of train rows carry a non-empty product name; **~59%** are empty.
- **495** distinct product names; the distribution is long-tailed — a small number of brands
  cover most labeled rows, with a heavy tail of rare/long names.
- Mean `ocr_text` length ≈ **124 characters / ~26 words** — the GT is the full on-image text,
  so naive trimming loses score.

### Key findings that shaped the design
- **Video-frame near-duplicates leak across folds.** The 4,892 images collapse to ~3,833
  hash-groups; ~64% sit in near-duplicate clusters (up to 17 frames from one video). A random
  CV split memorizes duplicates and inflates the estimate — fixed with **GroupKFold** + a
  fold-local catalog (per-fold product-F1 std ≈ 0.005, i.e. very stable).
- **Matching is the bottleneck, not raw OCR accuracy.** Even at 95%+ character accuracy,
  dropped diacritics, injected spaces (`Vinami k`) and truncated long names break exact match.
- **Rule-based canonicalization saturates around ~86% of the catalog;** the remaining ~14%
  (rare, long, heavily-corrupted names) need a learned head.
- **OCR-confidence filtering matters.** Low-confidence boxes hallucinate background text;
  dropping boxes below a confidence threshold reduced CER materially.

### Data-quality issues handled
| Issue | Symptom | Fix |
|-------|---------|-----|
| Near-duplicate frames | CV inflation, 64% affected | hash-group + GroupKFold |
| News/company noise in catalog | "BREAKING NEWS" predicted as product | ContextGate veto + catalog curation |
| Low-confidence OCR boxes | hallucinated background text | drop low-confidence boxes |
| Animated WebP saved as `.jpg` | image-read failures on test | PIL first-frame retry |
| Duplicate box text | inflated length / CER | dedup before aggregation + 500-char cap |

---

## 3. Pipeline selection — what was tried and why

### OCR recognizer
| Engine | Verdict | Reasoning |
|--------|---------|-----------|
| PaddleOCR (PP-OCRv6 det + mobile rec) | baseline, later replaced | fast and accurate detection, but the recognizer mis-reads Vietnamese tone marks → CER plateau |
| EasyOCR | rejected | worse CER than PaddleOCR on a held-out subset, slower |
| PaddleOCR recognizer fine-tune (pseudo-label) | rejected | pseudo-labels too noisy; holdout CER got *worse* |
| **VietOCR (`vgg_transformer`) + CRAFT detector** | **chosen** | Vietnamese-specialized, diacritic-preserving; CRAFT gives robust text-region detection. Fixed the exact tone-mark errors that capped PaddleOCR, improving **both** CER and downstream product matching |

**Why the recognizer swap was the highest-leverage OCR change:** error analysis showed the
detector was fine — the recognizer was the ceiling. Because cleaner text also feeds the product
head, fixing the recognizer is a *double win* (lower CER **and** higher product F1).

### Product-name extraction
Built as a multi-tier head, cheapest/highest-precision first, with a learned tail:

| Tier | Role | Outcome |
|------|------|---------|
| Exact lookup | catch clean, known names | high precision, limited recall |
| Brand rules / dictionary | canonicalize major brands (Vinamilk, TH, Nutifood, …) | **largest single gain** (~+0.056 LB); ~86% catalog coverage |
| Fuzzy match (RapidFuzz, threshold 95) | absorb OCR corruption | threshold swept; 95 optimal |
| LightGBM ranker | rank tail candidates | kept as ranker over the tail; candidate recall is the limiting factor |
| **ContextGate v2** | veto news/company false-positives | **veto-only** (never overrides a valid candidate) → safe precision filter |
| Alias canonicalization | normalize variants/typos to canonical form | cleans the final label |

These are fused in **`FusedProductHead`**: the ensemble proposes a candidate, ContextGate v2
can only *veto it to empty*, and canonicalization cleans whatever survives. The veto-not-
override rule is deliberate — it raises precision on distractors without dropping recall on
genuine products.

### Things that were rejected (and why)
- **Optimizing to the train naming convention** — raised train F1 but *dropped* the leaderboard
  (~−0.043): the train/test naming gap is real, so train-GT is a trap.
- **Brand-window product recall expansion** — F1 essentially unchanged; not worth the
  complexity.
- **Bigger input resolution / detection-parameter sweeps** — tied or worsened CER; the
  recognizer, not detection, was the bottleneck.
- **An evidence "product-supported-by-OCR" gate on the old noisy OCR** — over-rejected correct
  products because the OCR text was too dirty; only viable *after* the VietOCR swap.

---

## 4. Final pipeline

```
image
  │
  ├─ §2  OCR ──────────── fine-tuned VietOCR (vgg_transformer) + CRAFT detector
  │                       (diacritic-preserving Vietnamese transcription)
  │
  ├─ §3  Empty-Gate ───── logistic regression on OCR features; zeroes textless images
  │                       when P(textless) ≥ 0.60
  │
  └─ §4  FusedProductHead
          ├─ §4a Ensemble        lookup → dictionary → fuzzy → LightGBM (evidence overrides)
          ├─ §4b ContextGate v2  context scoring + news hard-block + rescue (veto-only)
          └─ §4c Canonicalize    alias / typo normalization
  │
  ├─ §5  GroupKFold (k=5) cross-validation — leak-free estimate
  ├─ §6  Fit final head + empty-gate on ALL labels → test inference
  └─ §7  Build & validate submission.csv (AC-1..AC-7 schema checks)
```

Everything is configured from one block at the top (`§0`): metric weights, `EMPTY_GATE_THR`,
`N_FOLDS`, the `RUN_OCR_FROM_SCRATCH` toggle (load precomputed OCR parquet for fast iteration,
or fine-tune VietOCR end-to-end), and data-path auto-detection.

---

## 5. Results

**Final composite: `0.6953`** (`0.6 · F1 + 0.4 · (1 − CER)`).

The score was reached by attacking the two halves of the metric in order — first lifting the
product side with the rule/ensemble/ContextGate head on PaddleOCR, then breaking the OCR
ceiling by swapping in fine-tuned VietOCR + CRAFT:

| Stage | Main change | Composite |
|-------|-------------|----------:|
| Submission baseline | end-to-end pipeline wired up | ~0.497 |
| OCR cleanup | low-confidence box filter, dedup, WebP retry | ~0.518 |
| Product rules | brand canonicalization (biggest single gain) | ~0.574 |
| Group propagation | borrow product from clearer sibling frames | ~0.587 |
| Learned tail | TF-IDF + LightGBM head for rare names | ~0.593 |
| **Recognizer swap** | **PaddleOCR → fine-tuned VietOCR + CRAFT, FusedProductHead** | **0.6953** |

Intermediate numbers are from the development experiment log; the recognizer swap is what moved
the score past the PaddleOCR plateau because it improved CER and product matching together.

### Validation discipline
- **GroupKFold (k=5)** with a fold-local catalog; per-fold product-F1 std ≈ 0.005.
- Every change logged with both a CV estimate and a leaderboard number, then explicitly
  accepted or rejected — no change shipped on CV alone.

### Error breakdown (OOF, oracle OCR)
The dominant remaining error buckets were *partial* matches (~22%), *wrong* names (~11%) and
*false positives* on empty images (~7%) — i.e. the product head, not OCR, is where the next
gains live.

---

## 6. Next steps

1. **Push the naming-convention calibration.** Build a canonical gazetteer for the top ~20
   products and A/B one naming question per submission (brand vs brand+line, diacritics on/off,
   domestic vs commercial form). This is the most direct remaining lever because the metric
   rewards the commercial convention, not the train labels.
2. **Re-enable the evidence gate on the clean VietOCR text.** It previously over-rejected on
   noisy PaddleOCR output; with diacritic-preserving VietOCR it should become a net positive.
3. **Harder group propagation.** Sweep the near-duplicate distance threshold and propagate from
   the highest-confidence sibling frame rather than majority vote.
4. **Targeted VietOCR fine-tuning.** Build clean crop→text pairs from high-agreement cases and
   fine-tune further to squeeze the last CER out of hard fonts/overlays.
5. **Lift candidate recall@k.** The LightGBM ranker is currently limited by candidate recall;
   better candidate generation would let the ranker contribute more on the tail.

---

## Repository layout

```
final_pipeline.ipynb   # the complete pipeline (run top to bottom)
PROJECT.md             # this document — full project write-up
README.md              # short overview
```
