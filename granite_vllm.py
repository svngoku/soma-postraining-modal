"""Granite Docling V2 2B on Modal: OpenAI-compatible vLLM endpoint + DocLang extraction client. Separate app from soma_vllm.py.

  uv run modal deploy granite_vllm.py                                                        # needs secret soma-vllm-key (same as Soma)
  uv run modal run granite_vllm.py --pdf data/src/benin.pdf --page 8 --out data/granite_out/p8   # or --image page.png
  uv run modal app stop granite-vllm

Shares the secret, Volume, HF cache and config loader with soma_vllm.py (imported, not modified).
Per the model card at the pinned revision: vLLM nightly + transformers==5.23.0 (vllm 0.34.0 pins transformers<5.23.0),
--model-impl transformers, MTP with 3 draft tokens (GRANITE_MTP=0 disables), prompt "<doclang>", skip_special_tokens=false.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

import soma_vllm as S  # sets sys.path for soma_posttrain, loads CFG; creates its own (unexported) app object

HERE = Path(__file__).parent
CFG, M, GRANITE, DATA, PORT = S.CFG, S.M, S.CFG["models"]["granite"], S.DATA, S.PORT
SERVED_NAME = "granite"
GPU = os.environ.get("GRANITE_VLLM_GPU", "L40S")
MTP = os.environ.get("GRANITE_MTP", "1") == "1"
# Card installs the nightly (no release has Granite Docling yet). Set GRANITE_VLLM_SPEC=vllm==X once one does.
VLLM_SPEC = os.environ.get("GRANITE_VLLM_SPEC", "vllm")
NIGHTLY = "https://wheels.vllm.ai/nightly"
TRANSFORMERS = "transformers==5.23.0"

app = modal.App("granite-vllm")
serve_image = S._with_code(
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(VLLM_SPEC, TRANSFORMERS, "huggingface_hub>=2.0.0", "pyyaml", pre=True, extra_index_url=NIGHTLY)
    .env({"HF_HOME": f"{DATA}/hf-cache", "VLLM_CACHE_ROOT": f"{DATA}/vllm-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("soma_vllm"))
client_image = S._with_code(modal.Image.debian_slim(python_version="3.12").uv_pip_install("pyyaml")
                            .add_local_python_source("soma_vllm"))


@app.function(image=serve_image, gpu=GPU, volumes={DATA: S.vol}, secrets=[S.hf_secret, S.key_secret],
              min_containers=0, scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=PORT, startup_timeout=900)
def serve():
    import subprocess
    cmd = [
        "vllm", "serve", GRANITE["id"], "--revision", GRANITE["revision"], "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0", "--port", str(PORT), "--dtype", "bfloat16", "--model-impl", "transformers",
        "--max-model-len", "32768", "--max-num-batched-tokens", "16384",  # card values; fits 1792px page + 16384 output
        "--max-num-seqs", "16", "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", json.dumps({"image": 1}),
    ]
    if MTP:
        cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3})]
    subprocess.Popen(cmd)  # --api-server-count 8 from the card skipped: needs ~32 CPUs, we run <=16 in flight


@app.function(image=client_image, secrets=[S.key_secret], timeout=1800)
def extract(img: bytes, mime: str) -> dict:
    """Runs on Modal so VLLM_API_KEY stays there. Streamed chat completion, raw DocLang kept (special tokens included)."""
    url = modal.Function.from_name("granite-vllm", "serve").get_web_url().rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": SERVED_NAME, "temperature": 0, "max_tokens": GRANITE["max_new_tokens"],
        "skip_special_tokens": False,  # vLLM extra sampling param; DocLang tags are special tokens
        "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}},
            {"type": "text", "text": GRANITE["prompt"]}]}]}).encode()  # no system prompt
    req = urllib.request.Request(url, body, {"Content-Type": "application/json",
                                             "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})
    t0, deadline = time.time(), time.time() + 1200
    while True:  # cold start: retry transient 5xx / connection errors
        try:
            resp = urllib.request.urlopen(req, timeout=900)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (502, 503, 504) or time.time() > deadline:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}")
        except urllib.error.URLError:
            if time.time() > deadline:
                raise
        time.sleep(10)
    text, finish, usage = [], None, None
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for c in chunk.get("choices", []):
                text.append((c.get("delta") or {}).get("content") or "")
                finish = c.get("finish_reason") or finish
    latency = round(time.time() - t0, 2)
    try:  # the actual nightly build serving this request, not the install spec
        vreq = urllib.request.Request(url.rsplit("/v1/", 1)[0] + "/version",
                                      headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})
        served = json.loads(urllib.request.urlopen(vreq, timeout=30).read())["version"]
    except Exception as e:  # metadata only; never fail the extraction over it
        served = f"unknown ({type(e).__name__})"
    return {"text": "".join(text), "finish_reason": finish, "usage": usage, "latency_s": latency,
            "model_id": GRANITE["id"], "model_revision": GRANITE["revision"], "vllm": served, "vllm_spec": VLLM_SPEC, "transformers": TRANSFORMERS,
            "mtp": MTP, "gpu": GPU}


@app.local_entrypoint()
def main(image: str = "", pdf: str = "", page: int = 0, out: str = "granite_out/page"):
    if bool(image) == bool(pdf):
        raise SystemExit("give exactly one of --image PNG/JPG or --pdf FILE [--page N]")
    if pdf:
        import pymupdf
        from soma_posttrain.render import render_page
        with pymupdf.open(pdf) as doc:
            img = render_page(doc[page], CFG["render"]["long_edge"])[0]
        mime = "image/png"
    else:
        img = Path(image).read_bytes()
        mime = "image/jpeg" if img[:3] == b"\xff\xd8\xff" else "image/png"
    r = extract.remote(img, mime)
    o = Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.with_suffix(".txt").write_text(r.pop("text"), encoding="utf-8")
    meta = {**r, "source": image or f"{pdf}#page={page}"}
    o.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {o.with_suffix('.txt')} + .meta.json | finish={meta['finish_reason']} usage={meta['usage']} "
          f"latency={meta['latency_s']}s" + ("  WARNING: truncated" if meta["finish_reason"] != "stop" else ""))
