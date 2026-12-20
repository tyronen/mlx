# How the Hacker News Prediction Works

The system predicts the **final score a HN story will get** — not as a single number, but as a full probability distribution (quantile regression). It's a two-phase pipeline: an offline training pipeline, and a Streamlit inference app.

## 1. Offline pipeline (`training/hn_predict/`, run in order)

### Step 1 — `prepare_indices.py`: build the word vocabulary
Loads the `OpenPipe/hacker-news` dataset from HuggingFace, keeps all stories plus a 1-in-8 sample of comments, tokenizes text (`common.utils.tokenize_text` — NFKC normalize, casefold, regex tokens), and calls `training/prepare_vocab.py` to keep tokens appearing ≥35 times. Outputs `word_to_ix.json` (plus token indices/counts, originally for a pretraining step).

### Step 2 — `process_items.py`: feature engineering → `data/posts.parquet`
Loads the full HN dataset and computes per-story features, all **leakage-safe** (only data available *before* the post, via cumulative stats shifted by one within each author/domain group):

- **Title heuristics**: word count, digit ratio, has question mark
- **Author history**: number of prior posts, posting rate per year, days since first/last post, % of posts that died or scored >1, and running min/max/mean of prior scores, comment counts, distinct commenters, thread depth, comment-arrival delays
- **Domain priors**: mean and expanding p95 of *previous* scores for the same domain
- Comment-tree stats (max depth, time to 1st/10th comment) computed by walking parent chains

### Step 3 — `build_cache.py`: inference cache → `data/inference_cache.pkl`
Stores each user's **most recent feature row** (a snapshot of their history), plus global min/max timestamps and column list. This lets the UI serve author features instantly without recomputing history.

### Step 4 — `mp_preprocess_data.py`: tensorize → `train.pt` / `val.pt`
Sorts posts chronologically, splits **90% train / 10% val by time** (no random split — avoids future leakage). Builds domain/TLD/user vocabularies **from train only** (index 0 = unknown; TLD vocab is top-5). Then, via a multiprocessing pool calling the shared `models.hn_predict_utils.process_row`, converts each row into:

- **Numeric features**: normalized year + sin/cos encodings of hour-of-day, day-of-week, day-of-year, log(num_posts), plus all the user-history columns
- **Title token indices** (variable length)
- **Domain / TLD / user embedding indices**
- **Target**: raw score, clipped ≥0

Numeric features are z-scored and clipped to ±25 (fp16-friendly); the mean/std/threshold are saved to `scaler.npz` so inference uses identical scaling.

### Step 5 — `train_hurdle_model.py`: train the model
Despite the filename, it's pure **quantile regression** (no separate hurdle classifier). Key details:

- **Model** (`models/hn_predict.QuantileRegressionModel`): a small MLP. Title token embeddings (256-d) are **masked mean-pooled** into one vector; domain (8-d), TLD (4-d), and user (8-d) embeddings are concatenated with the numeric features → dropout → two Linear+BatchNorm+ReLU layers (width = 4× input) → output layer with **5 heads**.
- **Targets are `log1p(score)`** to tame the heavy skew (46% of posts score ≤1).
- **Quantiles chosen from the actual data distribution**: `[0.46, 0.66, 0.75, 0.90, 0.97]` — deliberately aligned with natural score boundaries (≈1, 2, 3, 16, 100 points).
- **Loss** (`helpers.QuantileLoss`): standard pinball loss, `max(q·e, (q−1)·e)` averaged over heads.
- AdamW with a higher LR for word embeddings (3e-3 vs 1e-3), cosine schedule with warmup, grad clipping, batch size 8192, 5 epochs, wandb tracking.
- Validation metrics: MAE in log and linear space, per-score-bucket MAE, weighted MAE, and quantile **coverage** (does the 90th-percentile head actually cover 90% of targets?). Predictions are made monotone with `np.maximum.accumulate`. Best checkpoint saved to `data/best_quantile.pth` with config + quantile probs.

## 2. Inference (`ui/hn_predict_page.py` + `ui/hn_predict/`)

1. **Fetch data** (`hn_api.py`): the page can pull a random story from HN's `newstories.json` Firebase API, or fetch a specific item by ID, populating author/title/URL/time (and actual score for comparison).
2. **Predict** (`predict.py` → `model_handler.RegressorModelPredictor`): builds an `HNPostData` payload (by, title, url, epoch time) and calls the predictor, which at startup loads the checkpoint, vocabs, scaler, and user cache. Per request:
   - Looks up the author's cached history row (all zeros for unknown users) and swaps in the new title/url/time.
   - Runs the **exact same `process_row`** used in training, applies the saved z-score scaler + clip.
   - Forward pass → 5 quantile outputs in log space → `cummax` to enforce monotonicity → `expm1` back to points.
   - **Median** is interpolated between the 0.46 and 0.66 heads (since 0.5 isn't one of the trained quantiles).
3. **Display**: the page shows the median prediction, the five quantile values with labels explaining the score distribution, a 46th–97th percentile "confidence range," and the actual score side-by-side when available.

## Key design ideas

- **Distribution over point estimate**: because HN scores are extremely skewed, predicting quantiles is far more informative than a mean.
- **No leakage anywhere**: chronological split, shifted cumulative author/domain stats, train-only vocabularies and scaler.
- **Train/serve parity**: inference reuses `process_row`, the same vocabs, and the saved scaler, so features are computed identically.
- **Cheap serving**: author history is precomputed into a pickle cache; the model is a tiny MLP with mean-pooled title embeddings — no transformer needed at request time.

---

# How the Twin Towers Search Engine Works

The system is a **two-tower (dual-encoder) semantic search engine** over MS MARCO passages: a query tower and a document tower each map text into the same 400-d unit-vector space, so relevance = cosine similarity. Documents are encoded **once, offline**, into a Redis vector index; at query time only the query is encoded, and Redis does a KNN lookup. The pipeline: word2vec pretraining → triplet dataset → contrastive tower training → Redis indexing → Streamlit search UI.

## 1. Offline pipeline (`training/msmarco_search/`, run in order)

### Step 1 — `word2vec_prereq.py`: build the vocabulary
Loads `microsoft/ms_marco` v1.1 (train split), tokenizes queries + answers + passages with `common.utils.tokenize_text`, and calls the shared `training/prepare_vocab.py` with `min_freq=10`. That script counts tokens, keeps the frequent ones, and subsamples the token stream down to ~10M indices. Outputs `word_to_ix.json`, `indices.int32.npy`, `counts.int64.npy` under `data/msmarco_search/`.

### Step 2 — `word2vec.py`: pretrain word embeddings (skip-gram)
Trains **skip-gram with negative sampling** from scratch on the MS MARCO token stream:

- 400-d input/output embeddings, dynamic context window (1–2), 10 negative samples per pair drawn from a **unigram^0.75** distribution.
- Streams (center, context) pairs via an `IterableDataset`; batch 8192, Adam 3e-3, cosine schedule with warmup, mixed precision, gradient accumulation (optimizer step every 4 batches).
- Saves the input embeddings + vocab mappings to `data/word2vec_skipgram.pth` — this is the warm start for both towers.

Companion diagnostics: `eval/msmarco_search/word2vec_eval.py` sanity-checks the embeddings with analogy and similarity pairs; `analyze_vocab_coverage.py` measures how many MS MARCO tokens fall out-of-vocabulary.

### Step 3 — `preprocess_data.py`: triplet dataset → `data/ms_marco_data.pt`
Loads all three MS MARCO splits and builds a **document-frequency table** over every passage. The tokenizer (`models/msmarco_tokenizer.Word2VecTokenizer`) wraps the word2vec checkpoint:

- Adds `<PAD>` (index 0, zero vector) and `<UNK>` (index 1, mean of all word vectors); lowercase whitespace tokenization, truncated/padded to **128 tokens**.
- Its `embed(text)` method produces an **IDF-weighted mean** of word vectors (`idf = 1/log1p(df)`), used only for dataset construction.

`dataset.TripletDataset` then builds one **(query, positive, negative) triplet per query**: among the human-labeled selected (`is_selected=1`) and unselected passages, it picks the positive/negative pair with the **highest cosine similarity** of their IDF-weighted embeddings — i.e., the hardest starting negative. Queries lacking either class are skipped. Triplets store both token tensors and raw texts (the texts are needed later for hard-negative mining). Train/val/test datasets, the tokenizer, and the doc-frequency table are pickled into one `.pt` file.

### Step 4 — `train_models.py`: train the two towers
- **Model** (`models/msmarco_search.py`): `QueryTower` and `DocTower` are separate instances of the same `Tower` architecture — word embeddings initialized from word2vec (trainable, `padding_idx=0`) → **2-layer bidirectional GRU** (400-d) → concat the last forward/backward hidden states (800-d) → Linear 800→400 (Xavier init) → dropout 0.1 → **L2 normalize**. Separate weights let each side specialize for short queries vs. longer passages.
- **Loss** (`_contrastive_forward`): in-batch **contrastive / InfoNCE**. For a batch of B, embed queries, positives, and negatives; build a `[B × 2B]` logits matrix `q · [pos; neg]ᵀ / temperature` (temperature 0.05) and apply cross-entropy with the diagonal as labels. So every other query's positive *and* every mined negative act as negatives — B×2 candidates per query, not just one.
- **Hard-negative mining** (`mine_hard_negatives`, every 5 epochs after epoch 0): encode a random pool of 10,000 unique passages with the current doc tower, and for each query replace its negative with the **most similar non-positive passage** under the current model. Negatives get progressively harder as the model improves; the DataLoader is rebuilt each epoch to pick them up.
- **Optimization**: Adam with separate learning rates (query 2e-5, doc 1e-5), `ReduceLROnPlateau` on val loss, grad clipping 1.0, AMP + GradScaler on CUDA (plain fp32 on MPS), batch 256, up to 50 epochs, early stopping patience 5.
- **Validation metrics**: pos/neg cosine similarity distributions, margin (pos − neg) stats, retrieval accuracy (positive outranks negative), MRR, plus **embedding-collapse diagnostics** (mean pairwise similarity and per-dimension variance of query/pos/neg embeddings). Best-val-loss checkpoint (both towers' state dicts + config) saved to `data/twin_towers.pth`; final test evaluation and the model logged as a wandb artifact.

### Step 5 — `store_documents.py`: build the Redis serving index
Loads the trained **doc tower only**, extracts every passage from all splits with a unique ID (`{split}_{query_id}_{i}`), and:

- Encodes a **5% sample** of the corpus (`documents // 20`) in batches, L2-normalizing each embedding.
- Stores each doc as a Redis hash `doc:{id}` with `text` (truncated to 200 chars) and the raw float32 embedding bytes, via pipelined writes.
- Stores ground-truth mappings: `query_positive:{query}` and `query_all:{query}` sets, plus an `all_queries` set for random query selection.
- Indexes the same embeddings into a **Redis 8 VectorSet** `doc_vectors` via `VADD ... FP32` (element name = the `doc:{id}` hash key, so hits join straight to their text), writes metadata keys (`embedding_dim`, `total_docs`, `total_queries`), and saves an RDB dump for production. This replaced the original RediSearch `doc_index` (`FT.CREATE`).

## 2. Inference (`ui/msmarco_search/main.py` + `ui/msmarco_search_page.py`)

1. **Startup** (`main.py`): loads the checkpoint and instantiates **only the query tower** (the doc tower's work is already baked into Redis), plus the tokenizer and a Redis client (`REDIS_HOST`/`REDIS_PORT` env vars). Exposes `ping`, `version`, `search`, and `get_random_query` (picks from the `all_queries` set and searches it).
2. **Search** (`do_search`): tokenize the query → query tower forward pass (`no_grad`) → float32 embedding → `VSIM doc_vectors FP32 <bytes> COUNT 5 WITHSCORES`. VectorSet returns cosine rescaled to `(1+cos)/2`, so each score is mapped back with `similarity = 2·score − 1` (the scale the UI thresholds expect), and the element names are `doc:{id}` hash keys looked up for their text. Returns `(doc_id, similarity, text)` tuples.
3. **Built-in evaluation**: `search` also fetches the query's ground-truth positives from `query_positive:{query}`, reads their stored embeddings from Redis, and computes the **actual dot-product similarity** to the fresh query embedding. The response bundles retrieved docs, ground-truth similarities, latency (ms), and flags for whether the top result matches a ground-truth doc ID.
4. **Display** (`msmarco_search_page.py`, registered in `ui/webserver.py`): a Streamlit page where you type a manual query or pull a random one from the cached HF train split. It shows the model's top retrieved document side-by-side with the MS MARCO ground-truth positive(s) (color-coded similarity scores, expandable full result list and negative examples), plus a performance panel: exact-text match verdict, top similarity score, and search latency.

## 3. Origins and support scripts

The production code grew out of the **MLXTwoTowers** coursework repo (week 2), whose README documents the full workflow: train word2vec and the towers on a remote Computa GPU server, `scp` the artifacts (`word2vec_skipgram.pth`, `datasets.pt`, `models.pth`) back and forth, then `docker compose up` (FastAPI + redis-stack) and `store_documents.py` to serve search at `localhost:8000/search`. The original week folder has been absorbed into the unified layout: the pipeline lives in `training/msmarco_search/` + `models/` + `ui/msmarco_search/`, and the supporting scripts were sorted into role-based top-level directories and updated to the current APIs (`common.utils`, `models.msmarco_search`, `models.msmarco_tokenizer`, `training.msmarco_search.dataset`), checkpoint path (`data/twin_towers.pth`), and tokenizer call (`tokenizer(text)["input_ids"]`):

- **`eval/msmarco_search/`** — `verify_model.py` (embedding-collapse check), `evaluate.py` (batch retrieval metrics), `word2vec_eval.py` (analogy/similarity suite).
- **`diagnostics/msmarco_search/`** — the debugging toolkit below, plus the `debug_query_vector.npy` it diffs against.
- **`experiments/msmarco_search/`** — `download.py` / `pullDataset.py`, one-off HuggingFace dataset explorations.
- **`tests/msmarco_search/`** — the per-stage and end-to-end search checks.

### Word2Vec evaluation (`eval/msmarco_search/word2vec_eval.py`)
The fuller evaluation suite: analogy tests with hard accuracy (exact expected word) and soft accuracy (cosine of the target vector), similar/dissimilar pair separation, and per-category cohesion checks. (The earlier text8/300-d skip-gram variant — uniform negatives, in-memory (center, context) pairs — was retired when the week folder was consolidated.)

### Batch evaluation harness (`eval/msmarco_search/evaluate.py` → `eval_results.json`)
Calls the UI's `get_random_query()` **in-process** (no server needed) for N queries (default 100) and aggregates: exact-match rate, **Recall@1/3/5, MRR**, mean top-result and ground-truth similarities, average latency, and a weighted **overall score** (0.4·exact-match + 0.3·Recall@3 + 0.3·MRR) with a color-coded verdict. Raw per-query responses are saved to `eval/msmarco_search/eval_results.json`.

### The debugging toolkit (`diagnostics/msmarco_search/`) — anatomy of a "search returns garbage" investigation
Most of these scripts are a systematic, bisection-style hunt for why the canonical query *"does human hair stop squirrels"* retrieved irrelevant passages. Each isolates one stage of the pipeline:

- **Model collapse?** `eval/msmarco_search/verify_model.py` encodes several diverse texts through both towers and checks whether different inputs produce identical vectors. `tests/msmarco_search/test_anchor_adapter.py` compares a frozen-embedding query tower against the trained one to see whether fine-tuning the word2vec anchor actually improved query↔answer similarity.
- **Storage bug?** `check_redis_data.py` fetches stored vectors for different doc IDs and checks if they're identical (which would indict `store_documents.py`); `analyze_duplicates.py` groups Redis docs by text and measures embedding similarity of duplicates; `check_redis_index.py` dumps the index schema and indexed-doc count (written for the old RediSearch `doc_index`, so it now reports the index as missing).
- **Is the right answer even indexed?** `find_specific_doc.py` brute-force scans all `doc:*` texts for "human hair" + "squirrel" — the check that exposes whether the ground-truth passage made it into the (sampled) index at all.
- **Vector generation vs Redis query?** `compare_vectors.py` regenerates a "golden" query vector offline and diffs it against `diagnostics/msmarco_search/debug_query_vector.npy` — identical vectors mean the bug is in the Redis query, different vectors mean the served tower/tokenizer is in a corrupt state.
- **Similarity math** `debug_search.py`, `tests/msmarco_search/test_found_documents.py`, and `tests/msmarco_search/test_correct_similarity.py` compute manual dot products between the query embedding and stored (or freshly re-encoded) doc embeddings, comparing the expected answer's score against the bad top results and predicting what Redis's distance should be.
- **End-to-end** `tests/msmarco_search/test_full_search.py` runs the whole pipeline for the squirrel query and cross-checks Redis's top-5 against a manual brute-force similarity ranking (its KNN probes still target the legacy `doc_index` syntax). `check_training_data.py` is a stub for inspecting the training triplets.

## Key design ideas

- **Asymmetric serving cost**: the expensive doc encoding happens once offline; a live query costs one small GRU forward pass plus a Redis KNN — the classic two-tower trade-off (no cross-attention between query and doc, but sub-linear retrieval).
- **Unit-normalized embeddings everywhere** (towers, mining, index) so dot product, cosine similarity, and the Redis VectorSet score all agree.
- **Progressively harder negatives**: start with the most-similar labeled negative per query (IDF-weighted embedding heuristic), then re-mine with the live model every 5 epochs, on top of free in-batch negatives from the InfoNCE loss.
- **Warm start, then specialize**: word2vec skip-gram gives both towers a shared semantic vocabulary; separate towers with different learning rates fine-tune query vs. passage representations independently.
- **Ground truth in the index**: storing `query_positive` sets alongside the vectors makes the UI a live evaluation harness, not just a demo.
- Caveats worth knowing: only ~5% of passages are actually indexed, stored text is truncated to 200 chars, and the GRU consumes padding tokens without a mask (no `pack_padded_sequence`), so padding influences the final hidden state.

---

# How the 4-Way Digit Recogniser Works

The system reads **up to four handwritten digits at once** from a single 56×56 image (four 28×28 quadrants, any of which may be empty) and outputs them as a *sequence*, using a from-scratch **encoder–decoder transformer**: a ViT-style image encoder plus an autoregressive text decoder with cross-attention. It's essentially image captioning where the "caption" is the digits in reading order (TL, TR, BL, BR). Pipeline: synthetic composite dataset → transformer training → Streamlit drawing app with greedy decoding.

## 1. Offline pipeline (`training/complex_mnist/`, run in order)

### Step 1 — `create_composite_images.py`: synthesize the dataset
Downloads MNIST (with `RandomAffine(degrees=10, translate=0.1)` augmentation to mimic wonky mouse-drawn digits) and builds **composite images**:

- Each composite is a 56×56 canvas with four quadrant slots. A random subset of slots is filled with randomly chosen MNIST digits; the rest stay black.
- The number of digits per composite follows a fixed distribution: **40% four digits, 30% three, 20% two, 10% one** — so the model must handle partially-filled grids, not just full ones.
- Labels use a 13-token vocabulary: digits **0–9**, `START=10`, `END=11`, `BLANK=12`. An empty quadrant is labeled BLANK, so "nothing here" is an explicit token the model learns to emit (the UI displays it as "B").
- Each label list becomes a teacher-forcing pair: **input = `[START, l1, l2, l3, l4]`**, **target = `[l1, l2, l3, l4, END]`** — fixed length 5, no padding needed.
- 60,000 composites from the MNIST train split (random 80/20 train/val split) plus 10,000 from the test split, saved as stacked tensors to `data/composite_train.pt` / `composite_val.pt` / `composite_test.pt` (seeded 42 for reproducibility).

### Step 2 — `train_complex_model.py`: train the encoder–decoder
- **Model** (`models/complex_mnist.ComplexTransformer`), all attention implemented by hand (no `nn.Transformer*`):
  - **Encoder** (`BaseTransformer`, `use_cls=False`): `Patchify` uses a Conv2d with kernel = stride = **14** to cut the 56×56 image into **16 patch tokens** (each quadrant is exactly 2×2 patches) → LayerNorm → **learnable positional encoding** (trunc-normal init, with dropout on the PE itself) → **6 encoder layers**, each = unmasked multi-head self-attention (fused QKV projection, 8 heads) + FFN (256→1024→256, ReLU), both with residual + post-LayerNorm, dropout 0.1. Model dim 256 throughout.
  - **Decoder**: the 5-token input sequence goes through a 13×256 token embedding plus a **learnable 5-position embedding table**, then **6 decoder layers**, each = *causal-masked* self-attention (upper-triangular mask, so position *i* can't see future digits) → **cross-attention** (queries from the digit sequence, keys/values from the 16 image patches, unmasked — every decoder position can look at the whole image) → FFN, again residual + post-LN.
  - **Head**: Linear 256→13 over all 5 positions at once.
- **Training**: plain cross-entropy on the flattened (B×5, 13) logits vs targets; Adam 3e-4, batch 256, up to 20 epochs, grad clipping 1.0, `ReduceLROnPlateau` (patience 2, factor 0.5), early stopping after 2 non-improving epochs, AMP + GradScaler on CUDA (TF32 matmuls, flash SDP enabled), wandb tracking.
- **Metrics**: *token accuracy* (per-digit, END positions masked out) and *sequence accuracy* (all four labels correct — the number that matters for the demo). Best-val-loss checkpoint (state dict + config) saved to `data/complex_mnist.pth`; the best checkpoint is reloaded for a final test-set evaluation and logged as a wandb artifact.

## 2. Inference (`ui/complex_mnist_page.py`)

1. **Load**: `@st.cache_resource` loads the checkpoint, filters the saved config down to the keys `ComplexTransformer.__init__` actually accepts (via `inspect.signature`), and strips `_orig_mod.` prefixes from state-dict keys (left over from `torch.compile` during training).
2. **Draw**: four 280×280 `st_canvas` boxes (white stroke, width 15, on black) arranged 2×2. "Clear All" regenerates the canvases' random session-state keys to force fresh widgets.
3. **Preprocess** each canvas to match training: grayscale → tight bounding-box crop → center-pad to square **plus a 40px margin** → bilinear (antialiased) resize to 28×28 → `ToTensor` (0–1, same scaling as the MNIST transform — no mean/std normalization anywhere).
4. **Assemble**: the four 28×28 tensors are pasted into a (1, 1, 56, 56) composite in TL/TR/BL/BR order — the exact layout the model was trained on.
5. **Greedy autoregressive decode**: start with `[START, BLANK, BLANK, BLANK, BLANK]`; for each position 0…3, run the full model, take `argmax` of that position's logits, stop early on END, and **feed the predicted token back into the next input slot**. Up to 4 forward passes per prediction (no caching of encoder output or KV between steps).
6. **Display**: predictions rendered in a 2×2 green-bordered grid mirroring the canvases; token 12 shown as "B" (blank quadrant), missing positions left empty if the model emitted END early.

## 3. Origins and support scripts

The production code grew out of the **"Hyperparameter Hippies" MNIST coursework repo** (week 3, Tyrone & Dan), which trained on a remote Nvidia box (`send.sh` to sync code, `ssh.sh` to set up the environment, `uv run --group cuda124 ...` to train), deployed via Docker, and presented with a Slidev deck. The week folder has been absorbed into the unified layout:

- **Stage 1 — encoder-only ViT** (`training/complex_mnist/train_simple_model.py`): the single-digit predecessor. Trains `VitTransformer` (same `BaseTransformer` but `use_cls=True`, patch size 4 → 49 tokens on 28×28, CLS token → LayerNorm → 256→128→10 MLP head) on plain MNIST with a 90/10 split, AdamW + label smoothing 0.1, batch 2048, 5 encoders / 64 heads / FFN 2048, up to 95 epochs — config annotated as the approximate best from **wandb grid sweeps** (`sweeps/complex_mnist/` holds the CSVs and importance/trajectory plots), reaching ~99% test accuracy. Saves to `data/simple_mnist.pth`.
- **Stage 2 — encoder–decoder**: `training/complex_mnist/create_composite_images.py` / `train_complex_model.py`, with the model and token constants in `models/complex_mnist.py` (which absorbed the coursework `utils.py` alongside `common/utils.py`).
- **Profiling toolkit** (`diagnostics/complex_mnist/`): `profile_model.py` times the DataLoader in isolation vs. forward/backward passes on dummy GPU batches to find whether training is data-bound or compute-bound; `detailed_profile.py` runs `torch.profiler` (wait/warmup/active schedule, shapes + stacks) over dummy steps and exports TensorBoard traces to `diagnostics/complex_mnist/logs/profile` for operator-level bottlenecks.
- **Slides**: `slidev/complex_mnist/` (Slidev deck, run with `pnpm dev`).

## Key design ideas

- **Detection-free multi-digit reading**: no per-quadrant cropping or classifier at inference — one image in, one sequence out. The decoder's cross-attention learns *where* to look for each output position; quadrant order is implied purely by the label sequence.
- **Blank as a first-class token**: variable occupancy (1–4 digits) is handled inside the fixed 4-slot sequence via BLANK, rather than variable-length outputs — the 40/30/20/10 training distribution teaches the model when to emit it.
- **Train/serve parity**: the UI reproduces the training preprocessing exactly (0–1 scaling, square padding with margin, bilinear 28×28 resize, same quadrant layout), and the affine augmentation bridges MNIST's centered digits to freehand canvas drawings.
- **Hand-rolled transformer**: fused-QKV self-attention, explicit causal masking, separate Q/K/V cross-attention, post-LN residuals, learnable positional encodings on both sides — a compact teaching implementation of the full "Attention Is All You Need" + ViT stack.
- Caveats worth knowing: the loss is computed over all 5 positions *including* the END target (only the accuracy metrics mask END); the `train_pe` hyperparameter is accepted by `ComplexTransformer` but never forwarded — the encoder PE is always learnable; decoding re-runs the image encoder on every step (4 full forward passes per prediction); and decoding is greedy argmax with no beam search or confidence scores.

---

# How the Image Captioner Works

The system generates **a one-sentence English caption for a COCO image** using a "visual prefix" architecture: a frozen **CLIP ViT-L/14** vision encoder produces patch tokens, a small trainable **MLP projector** maps them into the embedding space of a frozen **Qwen3-0.6B-Base** decoder, and the projected image tokens are **prepended to the caption's token embeddings** so the LM generates text conditioned on the image. Only the projector and **LoRA adapters** (r=8, α=16, on the Qwen attention/MLP projections) ever train — it's the cheapest possible bridge between a pretrained vision model and a pretrained language model. Pipeline: COCO download → (optional) VL-synthesized captions → precomputed vision features → LoRA training → Streamlit demo with beam search, CLIP reranking, and a tiny LLM grammar polisher.

## 1. Offline pipeline (`training/image_caption/`, run in order)

### Step 1 — `download_coco.py`: get the images

Async httpx downloads of COCO from the Azure CDN — the explicit pivot away from week4's crawling disasters ("much faster and higher quality than Wikimedia Commons", no rate limiting). Images land in `data/coco/`.

### Step 2 — `synthetic_generator.py` + `fix_metadata.py`: captions (two flavors)

Training supports two caption sources, selected by `--official_captions`:

- **Synthetic ("base")**: `synthetic_generator.py` runs **Qwen2.5-VL-3B-Instruct** over every downloaded image with the prompt *"Describe this image precisely and concisely in a single sentence"*, writing `data/coco/metadata.csv`. `fix_metadata.py` then cleans it: strips the leading `"of "` (an artifact of the model continuing an implicit "A photo of…" framing) and applies sentence case, writing the result to `data/coco/captions.csv` — the file `image_caption_utils.get_coco` actually reads.
- **Official**: the human COCO annotations (`data/annotations/captions_train2017.json`), ~5 captions per image. This mode enables the dataset's **group-by-image** optimization (one feature vector shared across all of an image's captions).

### Step 3 — `precompute_images.py`: vision features → memmap

Runs the frozen CLIP-L/14 encoder (`models/image_caption.ImageEncoder`) over every image **once** and stores the patch sequences `[N, ≤257, 1024]` in fp16 as a **numpy memmap** (`.bin`) plus metadata (`.pt` + `.json`) keyed by filename, under `data/{coco,flickr}_features_max_vision_tokens_{T}.{bin,pt}`. The 257 tokens are CLS + 256 patches; `max_vision_tokens` shrinks the sequence via **adaptive average pooling** over patches (CLS always kept). Estimates required disk space before starting. Training is *mandatory-precomputed*: `train_models.py` refuses to run without matching metadata, and there is no online vision-encoding path — the GPU never wastes cycles re-encoding images it has already seen.

### Step 4 — `train_models.py`: train the projector + LoRA

- **Data** (`models/image_caption.ImageDataset` and subclasses): deterministic **80/10/10 split by image** (seed 42), so captions of one image never leak across splits; rows whose image file is missing are filtered out. Captions are tokenized with the **Qwen3-0.6B-Base tokenizer** (extended with `<IMG>`, plus BOS/PAD specials), wrapped `BOS … EOS`, and padded to a fixed **32 tokens**. In official-caption mode, `collate_fn` flattens grouped captions and `prepare_batch` uses `repeat_interleave` to expand one feature row per caption.
- **Model** (`CombinedTransformer`): image features → `MLPProjector` (Linear 1024→D, GELU, Linear D→D) → concatenated **in front of** the frozen Qwen token embeddings → the LoRA-wrapped causal LM (`inputs_embeds`, flash-attention-2 on CUDA) → logits sliced back to the text positions. Attention mask = 1s for the image prefix + non-pad text mask.
- **Loss**: standard shifted cross-entropy (predict token *i+1* at position *i*), pad ignored, **label smoothing 0.1**.
- **Optimization**: AdamW (lr 2e-4, wd 1e-3), cosine schedule with 10% warmup, AMP (bf16 autocast + GradScaler), gradient accumulation (4 steps), grad-norm clip 1.0, TF32 matmuls, optional `torch.compile(mode="max-autotune-no-cudagraphs")` — CUDA graphs explicitly disabled because they conflict with accumulation.
- **Memory robustness**: an `autotune_batching` warmup phase halves batch size / micro-batch size on CUDA OOM until a full forward+backward fits; the training loop *also* retries with a halved micro-batch on runtime OOMs. Micro-batches trade compute for memory with fraction-weighted losses.
- **Selection**: validate each epoch, save the best-val-loss checkpoint (uncompiled state dict + arch hyperparams) to `data/base_coco_model.pth` / `official_coco_model.pth` / `base_flickr_model.pth`, early-stop after `patience` non-improving epochs, reload the best and report test loss. wandb project `base-decoder`, with an optional random sweep over batch size, dims, lr, dropout, label smoothing, and patience. Per-epoch timing/throughput breakdowns (load / prepare / compute) are logged to find data-vs-compute bottlenecks.
- CUDA-only (RunPod/Computa box, RTX 5090-era code paths); non-CUDA devices log a warning and exit. `--finetune_from` allows warm-starting from another checkpoint (`strict=False`).

### Support — `coco_urls.py`: the serving manifest

Builds `data/coco_urls.json` — a small list of `{file_name, url, id, captions}` entries from the COCO annotation files (or a local image directory, mapping to `images.cocodataset.org` URLs). This lets the UI fetch demo images **by URL** and show human reference captions without shipping the multi-GB image dataset.

## 2. Inference tuning (`optimize_inference.py`)

A Streamlit-free copy of the UI's generation logic ("copied and adapted … to ensure identical behavior") that grid-sweeps decoding hyperparameters — beam width, length penalty, repetition penalty, no-repeat-ngram size, CLIP rerank on/off — over ~200 validation images with grouped ground-truth captions, scoring each config with **corpus BLEU** (sacrebleu) and printing per-hyperparameter impact trends (mean/median/best BLEU per value). This is how the UI's defaults (beam 3, length penalty 1.0, no-repeat 2-gram, CLIP rerank on) were chosen.

## 3. Inference (`ui/image_caption_page.py`)

A Streamlit demo that stitches the whole thing together:

1. **Image selection without local data**: loads the `coco_urls.json` manifest (falling back to COCO annotation JSONs with `coco_url` fields), fetches the chosen image over HTTP (Streamlit-cached bytes), and keeps the human reference captions for side-by-side display. "Random test image 🚀" picks a new sample and regenerates immediately.
2. **Live encoding**: the frozen CLIP-L/14 `ImageEncoder(max_vision_tokens=257)` runs on the fetched image (fp32 on MPS/CPU, bf16 on CUDA); features go through the trained `image_projection`, giving a `[1, 257, D]` visual prefix.
3. **Decoding**, two modes exposed in a sidebar settings form:
   - **Beam search** (default width 3): a hand-rolled beam loop over `model.decode_step` — which re-embeds image prefix + *all* tokens so far each step (no KV cache) — with length-normalized scores (`score / len^penalty`), repetition penalty, and no-repeat-ngram banning. Optionally **CLIP rerank**: the top beams are decoded to text and scored by a full CLIP-L/14 (`image_caption_utils.CLIPScorer`, cosine similarity of image vs. text embeddings); the most image-aligned caption wins.
   - **Sampling** (beam width 1): seeds generation with `BOS` + the prompt tokens *"A photo of"* to steer the **base** (non-instruct) model into descriptive English, then temperature / top-k / top-p sampling with the same repetition constraints.
4. **Grammar refinement** (default on): the raw caption is rewritten by **Qwen2.5-0.5B-Instruct** (bf16, `device_map="auto"`) with a system prompt to "fix grammar … do not add new information" — compensating for the base decoder's rough English.
5. **Display**: the caption is sentence-capitalized and shown next to a dataframe of the human COCO captions, with a link to the image on [cocodataset.org](http://cocodataset.org). All models are `@st.cache_resource`-loaded; the checkpoint's saved arch hyperparams reconstruct the `CombinedTransformer` exactly as trained.

## 4. Origins and support scripts

The production code grew out of the **"gg-clip-vit"** group repo (Week 4: CLIP and ViT), where the approach was prototyped — and mostly struggled. The week folder has been absorbed into the unified layout:

- **`experiments/image_caption/`**: `decoder.py` was the first sketch — CLIP ViT-B/32 + Google ViT-B/16-in21k, Flickr30k via HF datasets (`nlphuji/flickr30k`) or KaggleHub, and a Qwen3-0.6B tokenizer/model download. The production code later settled on CLIP-L/14 patches only (no separate ViT) and Qwen3-0.6B-**Base** + LoRA.
- **Data acquisition was the bottleneck**: `experiments/image_caption/image_puller.py` (Wikimedia Commons — throttled), `download_open_images.py` (outdated URLs, permission errors), `download_tfds_open_images.py` (also throttled), `download_open51.py` (attempted a 27 GB download). `benchmark_providers.py` systematically benchmarked six free image providers (COCO, Wikimedia, Open Images, Unsplash, Pixabay, Pexels) at concurrency levels 10–200 to find the least throttled — the empirical basis for the COCO/Azure-CDN pivot in `download_coco.py`. (Their imports were updated from the old project-local `utils` to `common.utils`.)
- **`slidev/image_caption/slides.md`** (Slidev deck, with pnpm/Netlify/Vercel scaffolding) documents the week candidly: a pie chart of "50% waiting for data", a list titled *"How to write 2000 LOC that do nothing useful"* (precompute took 10 min, `--base` training had infinite validation loss, the synthetic generator never ran, and the inference checkpoint just emitted "A a a a …" for every image), and lessons like "Use Network Volumes", "Do not underestimate Qwen", and **"Work backwards"**.
- The original **README workflow** was `send.sh` from the laptop → Computa GPU box → `precompute_images.py` → `train_models.py`, with the plan "Step 3: create images + captions (extension: VL-generated Q&A) → Step 4: train the transformer → Step 5: inference server based on Base plugged into earlier transformer" — exactly the pipeline that was rebuilt under `training/image_caption/`. The standalone project scaffolding (`pyproject.toml`, `uv.lock`, `requirements.txt`, `send.sh`, `setup.sh`, `ssh.sh`), `tyrone.ipynb` exploration notebook, and local data/wandb remnants were retired when the folder was consolidated.

## Key design ideas

- **Frozen on both ends, trainable bridge**: both foundation models (CLIP-L/14, Qwen3-0.6B-Base) stay frozen; only the MLP projector and LoRA adapters train. The image is injected as a *prefix of embeddings*, not through cross-attention — the decoder's existing causal attention does the grounding for free.
- **Precompute everything expensive**: vision features are encoded once into a memmap, so training epochs are pure decoder compute; the OOM autotuner + micro-batching + gradient accumulation squeeze the largest possible effective batch onto one GPU.
- **Base model + inference-time scaffolding**: instead of fine-tuning an instruct model, the raw base LM is steered at decode time — "A photo of" prompt (sampling), beam search with repetition constraints, CLIP reranking for image-alignment, and a separate 0.5B instruct model purely as a grammar polisher. Each fix is cheap and swappable.
- **Manifest-based serving**: the UI needs only a JSON of URLs + reference captions, never the image dataset — demo images are fetched and cached on demand.
- **Leakage-safe splits**: 80/10/10 split by *image* (not caption row), so the five human captions of one image never straddle train/val/test.
- Caveats worth knowing: the checkpoint/sweep hyperparameters `model_dim`, `ffn_dim`, `num_heads`, `num_decoders`, and `dropout` are **accepted and saved but effectively unused** — `token_proj` is an `Identity`, the projector's output dim is overridden to Qwen's hidden size, and LoRA dropout is fixed at 0.05, so sweeping them changes nothing; `backward_micro_batches` computes `total = input_ids.size(0) // 4` and only chunks over that range, so **only the first quarter of each expanded caption batch appears to receive gradients** (likely a leftover from pre-grouping code — validation, by contrast, uses all rows); there is **no KV cache**, so every decode step re-embeds the 257-token image prefix plus the full sequence, per beam; the "A photo of" prompt is used only in sampling mode, not beam search; the grammar refiner is a generative model and can subtly alter content despite its prompt; and `fix_metadata.py`'s docstring says it writes back to `metadata.csv` but it actually writes `captions.csv` (which is what training reads).

---

# How the Urban Sounds Classifier Works

The system classifies **4-second environmental audio clips into one of 10 UrbanSound8K categories** (air conditioner, car horn, children playing, dog bark, drilling, engine idling, gun shot, jackhammer, siren, street music). The core trick: treat audio as an *image* — convert each clip to a fixed-size log-mel spectrogram, then classify it with either a classic CNN or a ViT-style transformer encoder. Both variants are trained by the same script on the same data, as an architecture comparison (separate wandb projects: `cnn-classifier` vs `encoder-classifier`). There is no serving UI — this one is a training-side experiment.

## 1. Offline pipeline (`training/urban_sounds/`, run in order)

### Step 1 — `audio_data.py`: audio → spectrogram tensors on disk
Loads the `danavery/urbansound8K` train split from HuggingFace and runs `preprocess_audio` on every clip:

- Mix down to mono, **resample to 22.05 kHz** (torchaudio `Resample`) if needed.
- Truncate or zero-pad to **exactly 4 seconds** (88,200 samples) — a fixed canvas, like the digit recognizer's 56×56 grid.
- `MelSpectrogram(n_fft=2048, hop_length=512, n_mels=64)` → `log(mel + 1e-8)` → unsqueeze a channel dim, giving a **(1, 64, 173)** "image" (64 mel bins × 173 time frames).

A multiprocessing pool over all CPU cores (`pool.starmap` with `enumerate(raw_data)`) saves one `.pt` per clip, named `fold{f}_class{c}_item{i}.pt`, into `/tmp/processed_spectrograms`, plus a `metadata.json` listing every file's path, class ID, and fold. Preprocessing once means training never touches raw audio or resampling again.

### Step 2 — `train_model.py`: cross-validated training
`UrbanSoundDataset` reads `metadata.json` and lazily `torch.load`s each spectrogram per item. The split honors UrbanSound8K's **official 10-fold structure** (folds are designed so clips from the same source recording stay together — no near-duplicate leakage): for test fold *k*, validation is fold *(k+1) mod 10* and training is the remaining 8 folds, built as `Subset`s over fold indices. In practice `num_folds = 1` ("to save time only one fold"), so only fold 1 is trained/tested — but the full CV scaffolding (per-fold checkpoints, mean ± std reporting) is in place.

**Two models** (`models/urban_sounds.py`), selected by `--encoder`:

- **CNN baseline**: 4 blocks of Conv3×3 (channels 32→64→128→256) + BatchNorm + ReLU + MaxPool + Dropout2d(0.25), ending in `AdaptiveAvgPool2d((1,1))` so any spectrogram size works → dropout 0.5 → 256→128→10 MLP head.
- **AudioTransformer**: the same hand-rolled attention stack as the digit recognizer (fused-QKV `SelfAttention`, post-LN residuals, explicit `attention()` function). `SpectrogramPatchEmbedding` is a Conv2d with kernel = stride = **8**, cutting the 64×173 spectrogram into **8×21 = 168 patch tokens** (256-d) + LayerNorm → positional encoding (learnable by default, trunc-normal init, dropout on the PE itself; fixed sinusoidal available via `trainable=False`) → **4 unmasked encoder layers** (8 heads, FFN 256→512→256, dropout 0.15). **No CLS token**: classification uses `AdaptiveAvgPool1d` global average pooling over all patch tokens → LayerNorm → dropout → Linear 256→10. (The file also carries an unused `Decoder`/`CrossAttention` and a `VOCAB_SIZE = 13` placeholder — shared code lineage with `models/complex_mnist.py`.)

**Training details**: cross-entropy, AdamW (lr 8e-4, weight decay 1e-4), batch 512, up to 30 epochs, early stopping after 6 non-improving val-loss epochs, AMP via `common.utils.amp_components`, `--check` for a one-epoch smoke run, wandb logging of per-fold train/val loss and accuracy. Best-val checkpoint saved per fold (`data/cnn_model_fold_1.pth` / `data/encoder_model_fold_1.pth`), reloaded for the final test-accuracy evaluation.

**DDP-ready** (activated by `torchrun`'s `WORLD_SIZE` env var, NCCL backend): `DistributedSampler` on train/val with per-epoch `set_epoch`, rank-0-only **atomic checkpoint saves** (write `.tmp` then `os.replace`), val loss `all_reduce`d across ranks before the best-model decision, early-stop decision broadcast from rank 0 so all ranks exit together, and DDP unwrapping (`.module`) before saving/testing.

## Key design ideas

- **Audio-as-image**: one log-mel spectrogram representation serves both a CNN and a ViT — the architecture comparison is apples-to-apples because data, folds, optimizer, and schedule are identical.
- **Fixed 4-second canvas** makes every spectrogram the same shape, so no padding/masking logic is needed in either model; the transformer's global average pool replaces the CLS-token convention.
- **Fold-aware evaluation**: using the dataset's official folds (rather than a random split) keeps clips of the same recording out of both train and test.
- Caveats worth knowing: spectrograms live in `/tmp` (lost on reboot, must re-run step 1); only fold 1 is actually trained despite the 10-fold machinery; `DistributedSampler.set_epoch` is derived by *parsing the epoch number out of the tqdm description string* (fragile); there's no LR schedule; and the transformer's positional encoding is indexed by flattened patch order (mel-major), with no 2D-aware position scheme.

---

# How the Live Audio Transcriber Works

A **real-time speech-to-text demo with a human-in-the-loop fine-tuning button**: the browser streams raw microphone PCM over a WebSocket to a FastAPI server on a RunPod GPU box running HuggingFace Whisper; the server re-transcribes a rolling 29-second window every ~10 seconds and pushes back word-level timestamps; the UI stitches windows into a continuously-revised live transcript; and after stopping, you can correct the transcript and fire a **single gradient step** that adapts the served model to your voice/corrections. Unlike the other projects, nothing is trained from scratch offline — this is pretrained-Whisper serving plus optional online adaptation.

## 1. Backend (`api/server.py`)

FastAPI + uvicorn on port 8888 (`PORT` env), wide-open CORS, deployed behind a RunPod proxy. The lifespan handler loads `WhisperForConditionalGeneration` once (`WHISPER_MODEL_NAME` env, default `openai/whisper-tiny.en`; a commented model guide lists sizes/WER from tiny 39M up to large-v3 1.55B).

**Pipeline setup** (`_load_pipeline`): device cuda/MPS/CPU; **Flash-Attention-2 if available, else SDPA**; fp16 on CUDA, fp32 elsewhere. Per-model **`alignment_heads` are hard-coded** (tiny/tiny.en/base/base.en/medium/medium.en/large-v3) — these cross-attention heads are what make `return_timestamps="word"` possible, and the large-v3 list was empirically mined in `experiments/` (see below). A `WhisperTimeStampLogitsProcessor` is built with `begin_index = len(forced_decoder_ids)` and `_detect_timestamp_from_logprob=True`. The ASR pipeline runs with `chunk_length_s=29`, `stride_length_s=29/3`, beam search (`num_beams=4`), and `no_repeat_ngram_size=3`.

**`POST /model`** — hot-swaps to any Whisper checkpoint by name and rebuilds the pipeline (backs the UI's model dropdown).

**`WebSocket /ws`** — the streaming protocol:

1. Client sends binary frames of **little-endian Int16, mono, 16 kHz PCM**. The server appends them to a ring buffer capped at the last **29 seconds** (464,000 samples).
2. **Emission schedule**: first transcript after 3 seconds of audio (`INITIAL_SEND`), then every `29/3 ≈ 9.7` seconds. If the server falls more than a full window behind, it trims the ring and jumps straight to "now".
3. Each emission takes the most recent ≤29 s window, **appends 0.25 s of silence** (helps Whisper finalize the last word), normalizes to float32 (÷32768), and runs the pipeline. If any word timestamp comes back incomplete, it falls back to a second pass without timestamps and assigns **uniform word timings** across the buffer duration.
4. Reply JSON: `{chunk_id, text, tokens, word_timestamps, start_sec, duration}` — word timestamps are *window-relative*; `start_sec` is the absolute window start (total received seconds − window duration), so the client can place words on a global timeline. Per-chunk transcription time is logged.
5. An **empty binary frame means end-of-stream**: the server does one final flush pass over whatever remains in the ring, sends it, then closes with code 1000 ("flushed").

**`POST /train`** — the online correction loop:

- Accepts an uploaded **raw PCM file** (parsed as Int16 → float32; assumed 16 kHz — exactly what the frontend records) plus the corrected `transcript` string.
- Casts the model to fp32 (avoid NaNs), computes mel `input_features` and tokenized `labels` via the processor (with fallbacks for older processor APIs).
- **Freezes the encoder; trains only the decoder + LM head** — AdamW at lr 1e-6 over the trainable params.
- One teacher-forced forward (pre-loss) → single backward + grad-clip 1.0 + optimizer step → eval forward (post-loss). Original `requires_grad` flags are restored, the pipeline is rebuilt around the updated model, and `{pre_loss, post_loss, summary}` is returned.
- **In-memory only**: no checkpoint is written, so adaptations vanish on restart or model switch.

## 2. Frontend (`audio_transcode/`)

A React 19 + TypeScript + Vite SPA (package name still `tyrone-demo`, after its template repo in `week5/`). The server hostname is hard-coded to the RunPod proxy (`gb1maa23kmlnns-8888.proxy.runpod.net`, https/wss).

**Capture** (`src/App.tsx` + `public/pcm-processor.js`): `getUserMedia` → `AudioContext({sampleRate: 16000})` → an **AudioWorklet** that posts each 128-sample Float32 frame to the main thread → clamped Float32→Int16 conversion → frames are buffered until the WebSocket opens, then sent as raw `ArrayBuffer`s. No MediaRecorder, no codecs — just PCM. Every chunk is also accumulated in `recordedPCM` state for the Train button.

**Live transcript reconciliation**: each server message covers the window `[start_sec, start_sec + duration]`. The client offsets the word timestamps to absolute time, **removes any previously-displayed words overlapping `[windowStart, max(prevWindowEnd, windowEnd))`**, merges in the fresh words, and sorts by start time. Because every emission re-transcribes the whole rolling window, the tail of the transcript is continually revised as more audio arrives (words can change their minds); words entirely before the window are frozen. The joined token text (Whisper tokens carry their own leading spaces) fills an **editable textarea** — read-only while recording, auto-scrolling, with a stopwatch and a "Receiving more text…" indicator between Stop and the final flush.

**Stop**: sends an empty `ArrayBuffer` to trigger the server's flush; the socket close clears the processing flag.

**Train**: concatenates all `recordedPCM` into one `Blob` (`audio/pcm`), POSTs it to `/train` with the edited transcript, and prepends a `{summary, pre_loss, post_loss}` row to a results table — instant visible feedback on whether the correction step helped. The **model dropdown** (11 Whisper variants, UI default large-v3) POSTs `/model` on change.

## 3. Origins and support code (`week5/`)

`week5/` is the **rr-audio** repo — "Week 5 of Recurrent Rebels" — the research sandbox `api/` and `audio_transcode/` grew out of.

- **`tyrone/whisper.ipynb`**: the fine-tuning prototype. Loads openai-whisper `tiny`, transcribes a self-recorded `name.wav` ("My name is Tyrone."), plots the waveform and 80-bin log-mel spectrogram, then does a **manual training step**: builds the token sequence `[sot, language, transcribe, no_timestamps] + encode(text) + [eot]`, runs a teacher-forced forward, computes shifted cross-entropy (`pred[:, :-1]` vs `tokens[:, 1:]`), Adam at 1e-5, one `backward/step`, and re-measures the loss — the direct ancestor of `POST /train`.
- **`tyrone/analyze_json.py`**: mines CrisperWhisper's `head_results.json` for the best **word-timestamp alignment heads**: per-head F1 and IoU (0.1 s collar), top-20 tables, a combined `0.7·F1 + 0.3·IoU` score, 90th/95th-percentile cutoffs, and multi-head combination analysis. Outputs `data/large-v3_alignment_analysis.csv` and `data/large-v3_recommended_heads.json` — and the recommended 10 large-v3 heads in that JSON are **exactly the `alignment_heads` list hard-coded in `api/server.py`**.
- **`tyrone/chunks/`**: 50 paired `.webm`/`.wav` files from earlier browser-MediaRecorder chunk-upload experiments (the server still creates a `chunks/` directory at startup, a vestige of that approach).
- **`tyrone/send.sh` / `ssh.sh` / `setup.sh`**: the RunPod workflow — scp the private key/scripts to the box, apt-install tooling, clone rr-audio into `/workspace`, point the HF datasets cache at the network volume, and auto-generate a `constraints.txt` pinning torch/numpy to the system Python's versions before `pip install`. `tyrone/utils.py` (logging, device selection, AMP helpers) is the local precursor of `common/utils.py`; `pyproject.toml` is the laptop-only env (insanely-fast-whisper, onnxruntime-silicon, openai-whisper, librosa, rapidfuzz, …).
- **`tyrone-demo/`**: the original React + Vite template repo (only the stock README remains) that became `audio_transcode/` — hence the surviving package name.

## Key design ideas

- **Rolling-window re-transcription instead of incremental decoding**: every ~9.7 s the server re-runs Whisper on the last 29 s, so the transcript self-corrects as context grows; the frontend's time-range reconciliation merges the overlapping windows. Simple and robust, at the cost of bounded latency and repeated compute.
- **Word timestamps from alignment heads**: the per-model cross-attention head lists (empirically selected in week5) are what enable word-level timing, with a graceful uniform-timing fallback when Whisper returns incomplete timestamps.
- **Human-in-the-loop adaptation**: correct the transcript in the UI → one frozen-encoder, decoder-only gradient step at lr 1e-6 → pre/post loss shown immediately. The same recorded PCM serves both streaming and training, so no re-upload or format conversion is needed.
- **Zero audio dependencies in the browser**: AudioWorklet + raw Int16 PCM over WebSocket sidesteps MediaRecorder codecs entirely and matches Whisper's 16 kHz input exactly.
- Caveats worth knowing: one global pipeline serves all clients (a model switch or train step affects everyone); `/train` assumes headerless 16 kHz PCM and never persists weights; the ring buffer grows via `np.concatenate` per frame (O(n) copies); the frontend's server URL is hard-coded; and the UI's default selection (large-v3) doesn't match the server's startup default (tiny.en) until the dropdown is actually changed.

---

# How the Reddit TL;DR Summariser/Analyser Works

The system writes **TL;DR summaries of Reddit posts** using a small LLM (**Qwen/Qwen3-0.6B**) taken through the full **RLHF pipeline**: supervised fine-tuning (SFT) on human TL;DRs → a pairwise **reward model** trained on human summary preferences → **PPO** reinforcement learning against that reward. The "analyser" half is a Streamlit app that generates summaries from both the SFT and PPO models and has them judged side-by-side by the reward model *and* GPT-4. Unlike the other projects, this one lives entirely in `week6/` (the "Bayesian Buccaneers" week-6 repo — Arjuna, Tyrone & Ben) and has **not been ported** into the `training/` / `models/` / `ui/` structure; all paths below are relative to `week6/`. Everything is LoRA-based (PEFT) and trained on a RunPod GPU via `accelerate launch --mixed_precision bf16`, with the laptop↔GPU rsync workflow documented in the README.

## 1. Offline pipeline (run in order: `sft.py` → `reward.py` → `ppo.py`)

Shared constants live in `utils.py`: base model `Qwen/Qwen3-0.6B`, checkpoints under `data/sft`, `data/reward`, `data/ppo`, `max_input_length = 550`, and a `/dev/shm/.cache` RAM-disk cache dir. Every stage trains on only a **fraction of the dataset** (`scaling_factor` — 1/20 for SFT and reward, 1/100 for PPO), a deliberate "use less data" lesson from the slide deck. The prompt template is identical everywhere: `### TASK: Write a TL;DR summary for this Reddit post:\n\n{post}\n\nTL;DR:` (the raw dataset prompt is split on `POST:` to extract just the post body).

### Step 1 — `sft.py`: teach the base model the task
Loads `CarperAI/openai_summarize_tldr` (Reddit posts + human TL;DRs), takes the first 1/20 of train and valid, and builds `prompt`/`target` pairs. Tokenization concatenates prompt + " " + target, truncates/pads to 550 tokens, and sets **labels = input_ids with the prompt prefix masked to −100** — so the loss only trains the summary tokens (completion-only SFT).

- **Model**: Qwen3-0.6B in bf16 with Flash-Attention-2, wrapped in a **LoRA adapter** (r=8, α=32, dropout 0.05, targeting `q/k/v/o_proj` only). `use_cache=False` for training; pad token = EOS.
- **Training**: TRL `SFTTrainer`, fused AdamW (β₂=0.95), lr 2e-4 `constant_with_warmup`, batch 4 × grad-accum 2, exactly **one epoch** (`max_steps` computed from the hard-coded dataset size ÷ scaling factor), eval/save 8× per epoch, `load_best_model_at_end`, `EarlyStoppingCallback` (patience 3, threshold 0.001), wandb project `sft`. A `CustomTrainer` subclass tweaks the eval dataloader's worker count.
- **Output**: `merge_and_unload()` fuses the LoRA weights into the base, and the **full merged model** + tokenizer are saved to `data/sft` — so downstream stages load a plain causal LM, no adapter juggling. (`run_merge.py` is the standalone version of this merge, writing `data/sft-merged` from a saved adapter; `data/sft-separate` holds an adapter-only checkpoint.)

### Step 2 — `reward.py`: learn what humans prefer
Loads `CarperAI/openai_summarize_comparisons` (pairs of summaries where humans marked one `chosen` and one `rejected`). `create_comparison_dataset` drops pairs that are identical or under 5 words, and formats each side as `post + "\n" + summary`. `PairwiseDataset` tokenizes both sides (+ explicit `<|endoftext|>`) to 550 tokens with max-length padding, and **drops pairs whose tokenizations became identical after truncation** (they'd provide no learning signal). The resulting tensors are cached to `data/{train,val}_pairwise_dataset.pt` and mirrored into `/dev/shm` for fast reloads (`cache_pairwise_dataset`'s three-tier lookup).

- **Model** (`QwenRewardModel`, a hand-rolled `PreTrainedModel`): the merged SFT model gets a **fresh LoRA adapter (r=16)** plus a `Linear(hidden, 1, bias=False)` scalar head (init std 0.01). Forward runs the causal LM with `output_hidden_states`, scores every position, and reads off the score at the **last non-pad token** (`attention_mask.sum(1) − 1`) — the standard "reward at EOS" convention.
- **Loss**: `DataCollatorReward` stacks each batch as [all chosen; all rejected]; the loss is the Bradley-Terry pairwise objective **−log σ(score_chosen − score_rejected)**. The eval metric is simple preference accuracy: how often chosen outscores rejected.
- **Training**: plain HF `Trainer`, batch 4 × grad-accum 4, one epoch over 1/20 of the data, grad clip 1.0, val = 200 pairs. A **wandb grid sweep** (`--sweep`) searches lr {1e-4, 2e-4, 5e-4} × warmup {200, 400, 600} maximizing eval accuracy — the deck's "warmup and learning rate are decisive" lesson.
- **Output — a save/reload dance to get a standalone scorer**: merge the LoRA into the base, save as a causal LM to `data/reward/merged`, reload it as `AutoModelForSequenceClassification` with `num_labels=1`, `problem_type="regression"`, `ignore_mismatched_sizes=True` (fresh random score head), then **copy the trained `score` weights over** and save to `data/reward`. The result loads anywhere as a standard sequence-classification reward model.

### Step 3 — `ppo.py`: RL against the reward model
Rebuilds the TL;DR prompt dataset (1/100 scale, filtered to posts of **200–1000 characters**, tokenized to ≤1024) and assembles the classic **four-model PPO cast**:

1. **Policy**: merged SFT model + a new LoRA adapter (r=8) — the only thing PPO trains.
2. **Reference**: `create_reference_model(policy)` — a frozen copy (TRL disables the adapters), providing the KL anchor that stops the policy drifting into reward-hacking gibberish.
3. **Reward model**: `data/reward` loaded as `AutoModelForSequenceClassification` (bf16).
4. **Value model**: the SFT model loaded as sequence-classification with `num_labels=1` — a fresh value head estimating expected reward per token.

All four sit on the GPU simultaneously in bf16. Training uses TRL's `PPOTrainer`/`PPOConfig`: lr 4e-5 `constant_with_warmup` (warmup ratio 0.1), batch 16, 4 mini-batches, grad-accum 2, 1 PPO epoch. A custom DataLoader with `DataCollatorWithPadding` replaces the default (dynamic padding instead of 550-token fixed padding). The script logs throughput (samples/s, optimizer updates/s) to wandb and saves the result to `data/ppo`.

- **Final evaluation** (`utils.evaluate_normalized_reward_score`): for 20 held-out test posts, generate a summary (sampling, 100 new tokens), score it with the reward model, and **normalize by the reward of the human reference summary**: `σ(reward_gen) / σ(reward_ref)`. A ratio ≥1 means the model's summaries are, per the reward model, as good as or better than the human TL;DRs. Reported for both the reference model and the PPO model, so you can see the RL lift.

## 2. Inference (`inference.py` — Streamlit "Reddit Summary Model Comparison")

1. **Load**: a "Load Models" sidebar button triggers `@st.cache_resource` loading of **three full models** — SFT causal LM, PPO causal LM, and the reward classifier — plus their tokenizers, onto cuda/MPS/CPU. Requires `OPENAI_API_KEY` in the environment for the GPT-4 judge.
2. **Input**: paste a Reddit post (title + body + top comments recommended) or load one of two canned examples (a tech discussion, an advice request).
3. **Generate**: both SFT and PPO models get the identical task prompt (truncated to 1024 tokens) and generate up to **150 new tokens** with sampling at temperature 0.7; summaries are shown side-by-side.
4. **Judge #1 — the reward model**: each summary is scored as `"Post: {post}\nSummary: {summary}"` (truncated to 512 tokens); the higher score wins, with both scores and the winner shown as metrics.
5. **Judge #2 — GPT-4**: the post and both summaries go to `gpt-4` (temp 0.3, 300 tokens) asking which is better on accuracy/completeness/clarity; the free-text verdict is parsed by string matching ("Summary A is better", "choose A", …) into SFT/PPO/Unclear.
6. **Output**: a final results table comparing the two judges' verdicts, expandable full summaries, and a "Save Results" button that dumps everything (post, summaries, both evaluations) to a timestamped `results_{ts}.json`.

The deck shows this app deployed on a RunPod proxy (port 7860) as the week's demo.

## 3. Support scripts and artifacts

- **`sft_model_test.py`**: greedy-decoding sanity check on one validation post — prints the ground-truth TL;DR next to the SFT model's and the *untuned base* Qwen's summaries, making the SFT improvement visible. Prefers the merged model in `data/sft`, falling back to base + adapter from `data/sft-separate`.
- **`reward_model_test.py`**: standalone reward-model accuracy check on 50 comparison pairs (`test[2000:2050]`) — scores chosen vs rejected and reports agreement with the human preference.
- **`ppo_test.py`**: empty placeholder. **`hello.py`**: a Streamlit smoke test.
- **`data/`**: the cached pairwise tensors plus checkpoint dirs `sft/`, `sft-separate/`, `reward/` (with `merged/`), `ppo/`, and `bigreward/` / `smallreward/` — reward-model variants from the hyperparameter sweep.
- **`slides/`**: a Slidev deck (pnpm) for the week's presentation — time/money breakdowns (OOMs and "Debugging TRL" featured prominently), lessons learned ("TRL kind of sucks", "prompts matter", "warmup and learning rate are decisive", "use less data"), and the live demo link.
- **Env split**: `pyproject.toml` is the laptop-only uv env (torch 2.4.1, includes `praw` for Reddit API access, bert-score/rouge-score for summary metrics — neither actually used by the current scripts); `requirements.txt` is the GPU env (adds bitsandbytes).

## Key design ideas

- **Textbook RLHF on a tiny budget**: the full SFT → reward model → PPO chain on a 0.6B model, with LoRA at every stage (only attention projections trained), bf16 + Flash-Attention-2, and aggressive data subsampling — the entire pipeline fits on one rented GPU.
- **Merge between stages**: each stage fuses its LoRA into the base before saving, so the next stage always starts from a plain full-precision-behaving checkpoint; adapters are a training-time memory trick, not a serving format.
- **Reward at the last token**: the pairwise model reads a single scalar from the final non-pad position, trained with the −log σ(chosen − rejected) preference loss — the same signal PPO then optimizes, with a frozen reference model's KL penalty as the guardrail.
- **Normalized reward evaluation**: dividing generated-summary reward by human-reference reward turns an arbitrary scalar into an interpretable "≥1 = human-level" metric.
- **Two independent judges**: the trained reward model (cheap, but exploitable — it's the very thing PPO optimized) and GPT-4 (independent, expensive) cross-check each other in the UI, which is really an RLHF evaluation harness disguised as a demo.
- Caveats worth knowing: **train/serve format drift for the reward model** — it was trained on `post + "\n" + summary + <|endoftext|>` at 550 tokens, but the UI scores `"Post: …\nSummary: …"` at 512, and the normalized-reward eval re-prepends the prompt to a decode that *already includes it* (the prompt appears twice); SFT label masking covers only the prompt prefix, so **padding EOS tokens are included in the loss**; data subsampling takes a prefix (`select(range(...))`), not a random sample; dataset sizes for step math are hard-coded; the GPT-4 verdict is parsed with brittle string matching; and the `CustomTrainer` eval-dataloader worker tweak sets `num_workers` after the loader is built, so it likely has no effect.
