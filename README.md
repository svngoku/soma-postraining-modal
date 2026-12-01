# soma-post-training

Pipeline to improve Soma-1X Lite on complex tables, reading order and dense pages without hurting Lingala/Kikongo
transcription: Granite Docling V2 2B proposes candidate labels, two Soma LoRA adapters are trained and compared.
Plan: `soma-post-training-plan.md`. This repo is **milestone 1** (inventory, prepare, audit-splits) plus wired,
gated GPU inference (`infer --model granite|soma`).

All real work runs on Modal. Local runs are for unit tests only. Deps are managed with uv only.

## Setup

```bash
uv sync                      # Python 3.12, locked in uv.lock (modal + pytest in the dev group)
uv run pytest -q             # fast local tests; no network, no Modal
uv run python -m soma_posttrain --help
```

Modal (profile `svngoku`, client 1.2.2):

```bash
uv run modal profile current
uv run modal secret create huggingface-secret HF_TOKEN=hf_xxx      # name overridable: export SOMA_HF_SECRET=<name>
```

Volume `soma-posttrain-data` (mounted at `/data`) is created on first run. App name: `soma-post-training`.

## Run order

Every `modal run` prints a dry-run plan first (stage, resources, timeout, shard cap, estimated cost).
Add `--dry-run` to print it and stop.

```bash
# 0. plan only
uv run modal run modal_app.py --stage prepare --dry-run

# 1. inventory the HF bucket, tagged with rights status. Then fix bucket_path in configs/sources.yaml
uv run modal run modal_app.py --stage inventory --run-id m1-pilot

# 2. milestone 1 on CPU (cpu=8, 16 GiB): freeze approved sources, render 10 pages
uv run modal run modal_app.py --stage prepare --run-id m1-pilot --max-pages 10

# 3. audit (exit != 0 if anything is flagged)
uv run modal run modal_app.py --stage audit-splits --run-id m1-pilot

# 4. GPU (H200, paid): refused unless --confirm-paid
uv run modal run modal_app.py --stage infer --model soma    --run-id m1-pilot --max-pages 10 --confirm-paid
uv run modal run modal_app.py --stage infer --model granite --run-id m1-pilot --max-pages 10 --confirm-paid
```

Only `training_use: approved` sources in `configs/sources.yaml` are fetched. `pending` sources stay pending until a
reviewer records edition, evidence URL and decisions. Local equivalent of step 2 (fixture/dev only):
`uv run python -m soma_posttrain prepare --local-dir some/pdfs --run-id t1`.

## Artifacts on the Volume

```
/data/sources/<bucket_path>            frozen source files (hashes recorded in sources.jsonl)
/data/hf-cache/                        pinned model weights (GPU image)
/data/runs/<run_id>/
  run.json                             Run record: inputs hashes, model/prompt revisions, pins, resources, counts
  inventory.jsonl                      bucket objects + rights status
  sources.jsonl  pages.jsonl           versioned JSONL manifests (schema_version 1)
  images/<page_id>-<cachekey>.png      RGB PNG, 1792 px long edge
  text_layer/<page_id>.json            PDF text-layer words + boxes (unverified against the image)
  shards/<doc>-<start>-<end>.jsonl     per-shard page records (retry skips verified shards)
  audit.json                           findings
  infer/<model>/raw/<page_id>.{txt,json}  raw output + stop reason per page; infer/<model>/outputs.jsonl
```

`page_id = sha256(pdf_sha256:page_index)[:16]`; image cache keys include the render config and PyMuPDF version.

## Soma vLLM endpoint (separate app `soma-vllm`, `soma_vllm.py`)

OpenAI-compatible vLLM server for `AminiTech/Soma-1X-lite` (revision pinned from `configs/pilot.yaml`, served as model `soma`),
plus a test client that extracts one page. Does not touch the batch app. vLLM 0.34.0 is image-only (not in pyproject).

```bash
uv run modal secret create soma-vllm-key VLLM_API_KEY=$(openssl rand -hex 24)   # once; never printed
uv run modal deploy soma_vllm.py                                                # prints the endpoint URL
uv run modal run soma_vllm.py --image page.png                                  # or --pdf doc.pdf --page 0
uv run modal app stop soma-vllm                                                 # tear down
```

The client runs on Modal (key never leaves it), pulls the pinned `system_prompt.txt`/`user_prompt.txt`, calls the
endpoint with temperature 0, `enable_thinking=false`, max_tokens 16384, and writes `soma_out/page.txt` + `page.meta.json`
(finish_reason, usage, latency). `finish_reason != stop` means truncated. First call cold-starts (image build + weights
to `/data/hf-cache`, several minutes); later cold starts reuse the Volume caches.

Cost: scales to zero (`min_containers=0`, `scaledown_window=300`), billed per second while up. Default GPU L40S
(~$1.95/hr per modal.com/pricing, verify current rate); override with `SOMA_VLLM_GPU=A10|A100-80GB|H100`.

## Granite Docling vLLM endpoint (separate app `granite-vllm`, `granite_vllm.py`)

Same UX as Soma, for `ibm-granite/granite-docling-v2-2b` (revision pinned in `configs/pilot.yaml`, served as `granite`).
Reuses the `soma-vllm-key` secret, the Volume and HF cache; imports helpers from `soma_vllm.py` (unchanged).
Per the model card: vLLM nightly + `transformers==5.23.0` (vLLM 0.34.0 pins `transformers<5.23.0`), `--model-impl transformers`,
MTP with 3 draft tokens, prompt `<doclang>` with no system prompt, `skip_special_tokens=false`.

```bash
uv run modal deploy granite_vllm.py
uv run modal run granite_vllm.py --pdf data/src/benin.pdf --page 8 --out data/granite_out/p8   # .txt (raw DocLang) + .meta.json
uv run modal app stop granite-vllm
```

Env: `GRANITE_VLLM_GPU` (default L40S), `GRANITE_MTP=0` disables speculative decoding, `GRANITE_VLLM_SPEC=vllm==X` pins a
release once one supports Granite Docling (default is the nightly, so rebuilds are not reproducible).

## Release metrics (plan section 3)

- **Block F1 / match coverage**: one-to-one block matching, compatible label, box IoU >= 0.5.
- **Reading-order accuracy**: pairwise order on matched blocks.
- **TEDS (structure-only)**: table structure on matched tables; unmatched reference tables score 0; extra tables reported separately.
- **CER**: character edit distance / reference characters, per language (NFC for scoring only, diacritics kept).
- **Gate**: complex-table TEDS >= +3 over stock Soma and > gold-only; CER change <= +0.3 pts per priority language
  (95% paired bootstrap CI grouped by work); invalid/truncated pages stay in denominators.

## Not yet built

normalize, score, review import/export, build-dataset, benchmark, train, report, package (milestones 2-6);
a separately pinned vLLM image for Granite throughput trials (TODO in `modal_app.py`).
