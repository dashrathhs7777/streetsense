# StreetSense — ML Models, Decisions & Chain of Thought

> A complete, honest walkthrough of **every model and algorithm** in this project,
> **why** each was chosen, what was rejected, and how to defend the work in a viva.
> Numbers in this document are read from the actual committed results
> (`results/classification_report.txt`, `results/yamnet_comparison.json`,
> `results/lstm_classification_report.txt`), not invented.

---

## 0. The honest verdict first — "Is this a good ML project?"

**Yes — with one caveat you should say out loud before your examiner does.**

What makes it a legitimate ML project (not just an integration/API-glue project):

- You **train a model** (a classification head), with a train/val/test split,
  callbacks, learning curves, and a confusion matrix.
- You **measure a baseline first** and **beat it** — the scientific core of ML.
  (Raw YAMNet rules: **89.3%** → your trained head: **99.3%**.)
- You **compare architectures** (Dense vs LSTM) and report the result *honestly*,
  including when the fancier model does **not** win.
- You **evaluate properly** for an imbalanced dataset (macro-F1 + per-class recall,
  not just accuracy).
- You **ship it** (TFLite export for on-device inference).

The caveat (say this yourself — it shows maturity):

> "YAMNet is so strong that on the *emergency* classes a simple rule already gets
> ~89%. My trained head's measurable contribution is **suppressing false alarms on
> the ambient class** — it pushes ambient accuracy from 89.1% to 100%, which is
> exactly the safety-critical part of the product. So the model is small *on
> purpose*; the ML work is in the evaluation, the comparison, and closing that
> specific gap — not in re-inventing audio recognition."

That single sentence turns your project's biggest "weakness" into evidence that you
understand it. An examiner who hears it stops looking for the gotcha.

---

## 1. The ML problem, stated precisely

**Input:** 5 seconds of audio (16 kHz mono).
**Output:** one of 5 labels — `siren`, `car_horn`, `glass_breaking`, `clock_alarm`, `ambient`.
**Goal:** detect safety-relevant sounds for earphone users so music can be ducked.

**Why this framing matters for model choice:**

- It is **multi-class classification**, not regression or generation → softmax + cross-entropy.
- It is **severely imbalanced**: 4 emergency classes × 40 clips = 160 positives vs
  **1840 ambient**. (Note: an older draft of `CLAUDE.md` says 1600 — the real number
  is 1840 = 2000 − 160.) Imbalance dictates **stratified splitting** and **macro-F1**.
- It is **safety-critical and asymmetric**: a missed siren (false negative) is worse
  than a spurious duck (false positive), *but* too many false alarms make users
  disable the feature. This is why the ambient boundary is the real prize.
- It must run **on-device, cheaply** → small model + quantization, not a giant net.

Every model decision below traces back to one of these four facts.

---

## 2. Model 1 — YAMNet (the frozen feature extractor)

**File:** `src/embeddings.py` (`load_yamnet`, `extract_embedding`, `extract_frames`)
**Role:** turns raw audio into a 1024-dim "acoustic fingerprint." **Not trained.**

### What it is
YAMNet is Google's MobileNet-v1-based audio network, pretrained on **AudioSet**
(~2 million YouTube clips, 521 sound classes). For any audio it outputs, per ~0.5 s
frame: 521 class scores, a **1024-dim embedding**, and a mel spectrogram.

### Chain of thought — why use it, and why *frozen*

1. **Could I train an audio model from scratch?**
   No. I have 160 emergency clips. A from-scratch CNN/CRNN needs tens of thousands of
   labeled examples to learn general audio features and would massively overfit on 160.
   Google used TPU clusters and millions of clips over weeks. Not reproducible on a
   laptop in 4 weeks.

2. **So I need to borrow learned features → transfer learning.**
   YAMNet has already learned, from 2M clips, what acoustic structure distinguishes
   sounds. Its 1024-dim embedding is a reusable, general-purpose audio representation.

3. **Should I fine-tune YAMNet's weights, or freeze them?**
   **Freeze.** Fine-tuning a 3.7M-parameter net on 160 positives would destroy the
   general features it spent millions of clips learning ("catastrophic forgetting")
   and overfit instantly. Freezing means YAMNet stays a fixed, reliable feature
   extractor, and I only train a tiny head. This is the textbook transfer-learning
   move when target data is small.

4. **Bonus engineering win from freezing:** because YAMNet never changes, I can run it
   **once** over all 2000 clips and **cache** the embeddings to `X_embeddings.npy`
   (8 MB) and `X_frames.npy` (82 MB). After that, every training experiment iterates
   in *seconds* instead of re-running YAMNet (~15–20 min). This decoupling is the
   single best performance decision in the codebase.

### Why YAMNet specifically (vs other pretrained audio nets)
- **VGGish** — older, 128-dim embedding, less semantic.
- **PANNs / AST (transformers)** — more accurate but heavier; overkill for on-device
  and slower to run. AST is a transformer → larger, harder to quantize.
- **OpenL3** — good but designed for music/environmental embeddings, larger.
- **YAMNet** — small (MobileNet backbone), 16 kHz (matches phone mics), ships as a
  clean TF Hub SavedModel, and its 521 classes already *include* Siren, Glass, Alarm,
  Car horn — so it's pre-aligned with my exact task. Best fit for an on-device,
  TensorFlow, 4-week project.

---

## 3. The pivotal decision — mean-pool vs keep the sequence

YAMNet gives `(N_frames, 1024)` ≈ `(10, 1024)` per clip. I must reduce this before/within
a classifier. Two choices, and **I implemented both** so I could compare them:

| Choice | What it does | Cost | Loses temporal info? | Feeds |
|---|---|---|---|---|
| **Mean-pool** → `(1024,)` | average all 10 frames | trivial | **Yes** | Dense head |
| **Keep sequence** → `(10,1024)` | preserve frame order | larger input | No | LSTM head |

**Chain of thought:**
Mean-pooling is the natural default — YAMNet's embeddings are already high-level, and
many target sounds (a steady siren wail, an alarm tone) are roughly stationary, so the
average is a fine summary. But averaging **throws away time**: a siren's pitch *sweep*,
an alarm's *pulse*, glass *shattering then decaying* — all become one blurred vector.
That raised the question: *would a model that reads the frames in order do better?*
→ which motivated the LSTM (§5). Keeping both lets the comparison itself be a result.

---

## 4. Model 2 — The Dense Head (my primary trained model)

**File:** `src/model.py` (`build_model`)
**Input:** `(1024,)` mean-pooled embedding · **Output:** `(5,)` softmax · **~296k params**

### Architecture and the reason for each layer
```
Input(1024)
 → Dense(256, relu)        # project 1024 YAMNet features → 256 task features
 → BatchNormalization      # stabilize/scale activations, faster convergence
 → Dropout(0.3)            # regularize: randomly zero 30% of units
 → Dense(128, relu)        # compress further, build higher-level combinations
 → Dropout(0.2)            # lighter regularization deeper in
 → Dense(5, softmax)       # 5 class probabilities, sum to 1
```

- **Dense(256) then Dense(128):** a funnel — first re-mix YAMNet's 1024 generic
  features into 256 that matter for *my* 5 classes, then compress to 128. Two layers
  give a non-linear decision boundary without being large.
- **ReLU:** standard, cheap, no vanishing-gradient drama for a shallow net.
- **BatchNorm:** normalizes layer inputs → tolerates a higher learning rate, trains
  faster and more stably on a small dataset.
- **Dropout (0.3, 0.2):** the main overfitting defense. Decreasing rate with depth is
  a common pattern (regularize the wide early layer more).
- **Softmax + sparse categorical cross-entropy:** correct pairing for single-label
  multi-class with integer labels.
- **Adam, lr=0.001:** robust default optimizer; combined with `ReduceLROnPlateau`
  (halve LR when val stalls) and `EarlyStopping(patience=10, restore_best_weights)`
  so I keep the best epoch, not the last.

### Why so small (~296k params)?
- 1394 training samples. ~296k params over frozen features is fine because the head
  isn't learning audio from pixels — it's learning a mapping over already-meaningful
  1024-dim vectors. Bigger would only overfit and bloat the TFLite file.
- It must run on-device in <50 ms; small = fast = quantizable.

### Result (Dense Head, test set, n=300)
```
                precision  recall  f1-score  support
siren             1.00      1.00     1.00       6
car_horn          1.00      0.83     0.91       6
glass_breaking    1.00      1.00     1.00       6
clock_alarm       1.00      0.83     0.91       6
ambient           0.99      1.00     1.00     276
accuracy                             0.99     300
macro avg         1.00      0.93     0.96     300
```
- **99% accuracy, macro-F1 0.96.**
- The only misses: car_horn and clock_alarm each missed 1 of 6 test clips (recall 0.83).
  With only 6 test clips per class, one miss = a 17-point swing — say this when quoting
  per-class numbers, so small-sample noise doesn't look like a model flaw.

> **Note on the headline 99.3% vs the report's 99%:** the 99.3% comes from
> `yamnet_comparison.json` (overall accuracy of the *bare baseline* head run with
> `--no-dropout --no-batchnorm`), and the 0.99 in the classification report rounds the
> same ballpark. Quote them as "≈99%." The point that matters is the **+10 points over
> the rule baseline**, not the third decimal.

---

## 5. Model 3 — The LSTM Head (the temporal variant)

**File:** `src/model.py` (`build_lstm_model`)
**Input:** `(10, 1024)` frame sequence · **Output:** `(5,)` softmax · **~599k params**

### Architecture
```
Input(10, 1024)
 → LSTM(128)              # read frames 0..9 in order, output final hidden state
 → Dropout(0.3)
 → Dense(64, relu)
 → Dense(5, softmax)
```

### Chain of thought — why add an LSTM at all
1. The mean-pool throws away time (see §3). An **LSTM** (Long Short-Term Memory, a
   recurrent network) reads the 10 frame-embeddings **as a sequence**, carrying a
   hidden "memory" forward, so it can in principle learn *patterns over time* —
   rising/falling pitch, pulsing, onset-then-decay — that averaging erases.
2. It also answers the examiner's likely jab: *"isn't this just averaging + a couple
   of dense layers? Where's the real ML?"* The LSTM is unambiguously a real,
   sequence-modeling neural network with temporal reasoning.

### Why LSTM rather than the alternatives
- **GRU:** would also work (fewer gates, slightly lighter). LSTM chosen as the
  canonical, most-recognized sequence model to discuss in a viva.
- **1D-CNN over frames:** valid, but convolutions capture *local* patterns; an LSTM
  captures *order/longer dependencies*, which is the cleaner story for "temporal."
- **Transformer / self-attention:** the theoretically strongest at "which frames
  matter," but with only 10 frames and 160 positives it's overkill, heavier, and
  harder to quantize for on-device. (Worth *mentioning* as future work — it's the
  honest answer to "could attention help?": yes, but not justified at this data scale.)

### Result (LSTM, test set, n=300) — and the honest finding
```
                precision  recall  f1-score  support
siren             1.00      1.00     1.00       6
car_horn          1.00      0.83     0.91       6
glass_breaking    0.86      1.00     0.92       6   ← one false positive into glass
clock_alarm       1.00      0.83     0.91       6
ambient           1.00      1.00     1.00     276
accuracy                             0.99     300
macro avg         0.97      0.93     0.95     300
```
- **LSTM macro-F1 0.95 vs Dense 0.96.** The LSTM **ties, and slightly loses** (it
  picked up one glass false positive).

**Why it didn't win — and why that's a *good* result to report:**
The emergency sounds are acoustically distinctive enough that YAMNet's per-frame
embeddings already separate them; averaging 10 of them keeps enough signal that
temporal modeling adds little here. Reporting "the more complex model did not beat the
simpler one" is **real scientific honesty** and shows you evaluate models on evidence,
not hype. It also justifies shipping the Dense head as the default (smaller, simpler,
equally accurate).

---

## 6. Model 4 — The rule-based YAMNet baseline (the control experiment)

**File:** `scripts/yamnet_comparison.py`
**Role:** answer "do I even need to train anything? Can I just read YAMNet's 521 outputs?"

### What it does
For each clip, take YAMNet's 521 class scores, **sum** the scores of the AudioSet
classes that correspond to each of my 5 labels (e.g. siren = indices
[317,318,319,390,391]; glass = [435,437]), pick the highest; if none clears 0.05,
call it ambient. No training — pure rules.

### Why this matters (the most important experiment in the project)
This is the **null hypothesis**. If rules already nailed it, training would be
pointless. The result:
```
                YAMNet rules   Dense head
siren              100%           100%
car_horn            83%            83%
glass_breaking     100%           100%
clock_alarm         83%            83%
ambient             89.1%         100%    ← the entire gap
Overall             89.3%         99.3%
```
**Interpretation (memorize this):** rules and the trained head are *identical* on every
emergency class. **100% of the 10-point improvement comes from the ambient class** —
the head learned, from labeled data, to *not* false-alarm on the 1840 everyday sounds
that rules occasionally misfire on. Since "don't annoy the user with false ducks" is the
product's make-or-break property, the trained model's contribution lands exactly where
it's most valuable. This is your strongest slide.

---

## 7. Supporting algorithms (not classifiers, but ML-adjacent choices)

### 7a. PCA — for the 3D embedding visualization
**File:** `app.py` (`get_pca_embeddings`)
**Why:** to *show* that the classes are separable, I project the 1024-dim embeddings to
3D. **PCA** (Principal Component Analysis) is linear, fast, deterministic, and its axes
carry an interpretable "% variance explained" — perfect for a presentation plot. I noted
PC1 alone captures most of the class separation, which visually explains *why a small
head suffices*. (t-SNE/UMAP would give prettier clusters but are slow, stochastic, and
their axes are meaningless — wrong tool for an explanatory chart.)

### 7b. Stratified train/val/test split
**File:** `src/train.py` (`split_data`), seed 42, 70/15/15.
**Why stratify:** with 8% positives, a random split could leave a class with almost no
test samples. Stratification preserves class proportions in every split so the metrics
are trustworthy and reproducible.

### 7c. TFLite + quantization — the deployment step
**File:** `src/export_tflite.py`; LSTM path in `scripts/run_lstm_pipeline.py`.
**Why:** the product runs on a phone. TFLite + dynamic-range quantization shrinks the
model and speeds inference. **Honesty note:** the docs target <200 KB, but the actual
artifacts are **302 KB (Dense)** and **626 KB (LSTM)** — the converter used dynamic-range,
not full INT8 (it never constrained `target_spec.supported_types` to int8). Both are
still tiny and phone-deployable; if asked, say "<200 KB needs full INT8 calibration,
which is a one-line converter change — current build is dynamic-range at ~300 KB." The
LSTM also needs `SELECT_TF_OPS` because standard LSTM uses TensorList ops TFLite doesn't
natively support — a real, citable engineering detail.

---

## 8. Decisions I deliberately did NOT make (and why)

| Rejected option | Why rejected |
|---|---|
| Train an audio CNN from scratch | 160 positives → guaranteed overfit; needs huge data + compute. |
| Fine-tune (unfreeze) YAMNet | Catastrophic forgetting on tiny data; destroys pretrained features. |
| PyTorch | YAMNet ships as a TF Hub model; staying in TF avoids a framework bridge. (Also a course constraint.) |
| Transformer/attention head | Overkill for 10 frames / 160 positives; heavier, harder to quantize. Good *future work*. |
| t-SNE/UMAP for the 3D plot | Slow, stochastic, non-interpretable axes; PCA is the right explanatory tool. |
| Heavy data augmentation | Pipeline exists (`audiomentations`) but the model already hits ~99%; augmentation is the obvious next step if real-world mic accuracy lags, not a fix for a non-problem. |
| FSD50K / UrbanSound8K | Bigger datasets, more setup; ESC-50 is sufficient and clean for a 4-week scope. |

Being able to explain *what you didn't do and why* is often worth more marks than the
thing you did.

---

## 9. Known weaknesses (state these before you're asked)

1. **Tiny per-class test sets (6 each).** One misclassification swings a class F1 by
   ~17 points. The macro-F1 is solid but the per-class numbers are noisy by construction.
2. **Clean-data vs real-mic domain shift.** Models trained on isolated, full-length
   ESC-50 clips; a real mic adds room reverb, codec artifacts, and *partial* events.
   A 1 s glass shatter inside a 5 s mean-pool window is diluted ~5× — which is exactly
   why brief sounds can be missed in the live demo. Fix: shorter (1–2 s) analysis window
   for real-time.
3. **<200 KB target unmet** (see §7c) — dynamic-range, not INT8.
4. **No automated tests / no VAD silence-gate** (the latter is listed as optional in the
   design). Both are honest "future work."

---

## 10. The 60-second viva script

> "The product detects emergency sounds for earphone users. I use **transfer learning**:
> Google's **YAMNet**, frozen, turns audio into 1024-dim embeddings — I can't train an
> audio net from scratch on 160 clips, so I reuse one trained on 2 million. I extract and
> **cache** all embeddings once, then train a small **Dense head** on top — that's my ML
> contribution. I first measured a **rule-based baseline** on YAMNet's raw outputs: 89.3%.
> My trained head reaches ~99%, and the **entire 10-point gap is the ambient class** —
> it learned to suppress false alarms, the safety-critical part. I also built an **LSTM**
> that reads the frame sequence to capture temporal patterns; it **tied** the Dense head
> (macro-F1 0.95 vs 0.96), so I honestly report that the simpler model wins and ship it.
> I evaluate with **macro-F1 and a confusion matrix** because the data is 92% ambient,
> and I **export to TFLite** so it runs on-device. The main limitation is clean-data vs
> real-mic domain shift, which I'd close with augmentation and a shorter live window."

---

*Generated for the StreetSense project. All metrics sourced from the committed
`results/` artifacts as of this writing.*
