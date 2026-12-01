"""Soma-1X-lite on Modal: OpenAI-compatible vLLM endpoint + extraction test client. Separate app from modal_app.py.

  uv run modal secret create soma-vllm-key VLLM_API_KEY=$(openssl rand -hex 24)   # once
  uv run modal deploy soma_vllm.py                                                # endpoint, scales to zero
  uv run modal run soma_vllm.py --image page.png                                  # or --pdf doc.pdf --page 0
  uv run modal app stop soma-vllm

The API key never leaves Modal: the client function runs remotely with the secret mounted.
vllm is image-only (not in pyproject.toml).
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent / "src"))  # macOS can flag the editable .pth hidden, which Python skips
from soma_posttrain.schemas import load_yaml

HERE = Path(__file__).parent
CFG = load_yaml(HERE / "configs" / "pilot.yaml")  # in the container this resolves to /root/configs
M, SOMA = CFG["modal"], CFG["models"]["soma"]
DATA, PORT = "/data", 8000
SERVED_NAME = "soma"
# Soma-1X-lite = 2.21B params bf16 (~4.4 GB). Only 6 of 24 layers are full attention (2 KV heads x 256 dim), so KV is
# ~12 KB/token. Any 24 GB+ GPU fits; L40S (48 GB) leaves ample room for 1792px pages + 16k output at 16 sequences.
GPU = os.environ.get("SOMA_VLLM_GPU", "L40S")
VLLM_VERSION = "0.34.0"  # newest on PyPI at time of writing (2026-11-16); registry has Qwen3_5ForConditionalGeneration

app = modal.App("soma-vllm")
vol = modal.Volume.from_name(M["volume"], create_if_missing=True)
hf_secret = modal.Secret.from_name(os.environ.get("SOMA_HF_SECRET", M["hf_secret_default"]))
key_secret = modal.Secret.from_name("soma-vllm-key")  # key VLLM_API_KEY; vllm reads it from the environment (not argv)


def _with_code(img: modal.Image) -> modal.Image:
    return img.add_local_dir(str(HERE / "configs"), "/root/configs").add_local_python_source("soma_posttrain")


serve_image = _with_code(
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub>=2.0.0", "pyyaml")
    .env({"HF_HOME": f"{DATA}/hf-cache", "VLLM_CACHE_ROOT": f"{DATA}/vllm-cache", "HF_XET_HIGH_PERFORMANCE": "1"}))
client_image = _with_code(
    modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub==2.5.0", "pyyaml")
    .env({"HF_HOME": f"{DATA}/hf-cache"}))


@app.function(image=serve_image, gpu=GPU, volumes={DATA: vol}, secrets=[hf_secret, key_secret],
              min_containers=0, scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=PORT, startup_timeout=900)
def serve():
    import subprocess
    subprocess.Popen([
        "vllm", "serve", SOMA["id"], "--revision", SOMA["revision"], "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0", "--port", str(PORT), "--dtype", "bfloat16", "--tensor-parallel-size", "1",
        "--max-model-len", "32768",  # card uses 32768: ~3k image tokens at 1792px + 16384 output fits
        "--max-num-seqs", "16", "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", json.dumps({"image": 1, "video": 0}),
        "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),  # per model card
    ])


@app.function(image=client_image, volumes={DATA: vol}, secrets=[hf_secret, key_secret], timeout=1800)
def extract(img: bytes, mime: str) -> dict:
    """Runs on Modal so VLLM_API_KEY stays there. Pinned prompts -> streamed chat completion (stream keeps the
    connection alive past Modal's HTTP timeout on long generations)."""
    from huggingface_hub import hf_hub_download
    prompts = {n: Path(hf_hub_download(SOMA["id"], n, revision=SOMA["revision"])).read_text(encoding="utf-8")
               for n in ("system_prompt.txt", "user_prompt.txt")}
    url = modal.Function.from_name("soma-vllm", "serve").get_web_url().rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": SERVED_NAME, "temperature": 0, "max_tokens": SOMA["max_new_tokens"],
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": prompts["system_prompt.txt"]},
                     {"role": "user", "content": [
                         {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}},
                         {"type": "text", "text": prompts["user_prompt.txt"]}]}]}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json",
                                             "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})
    t0, deadline = time.time(), time.time() + 1200
    while True:  # cold start: the gateway holds the request, but retry transient 5xx / connection errors anyway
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
    return {"text": "".join(text), "finish_reason": finish, "usage": usage, "latency_s": round(time.time() - t0, 2),
            "model_id": SOMA["id"], "model_revision": SOMA["revision"], "vllm": VLLM_VERSION, "gpu": GPU}


@app.local_entrypoint()
def main(image: str = "", pdf: str = "", page: int = 0, out: str = "soma_out/page"):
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
