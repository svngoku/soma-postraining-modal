"""One-GPU, one-page-at-a-time inference with each model's native processor/prompt. Saves raw output + stop reason.
Needs the 'gpu' extra (torch, transformers). Imports are lazy so the CPU path never loads them."""
import hashlib
import json
import os
import time
from pathlib import Path

from .schemas import Page, read_jsonl, update_run


def _atomic(path: Path, text: str):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _load(key: str, m: dict):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    kw = dict(revision=m["revision"])
    processor = AutoProcessor.from_pretrained(m["id"], **kw)
    if key == "soma":
        from huggingface_hub import hf_hub_download
        from transformers import Qwen3_5ForConditionalGeneration  # unverified on transformers 5.23.0 until first GPU run
        model = Qwen3_5ForConditionalGeneration.from_pretrained(m["id"], dtype=torch.bfloat16, device_map="auto", **kw)
        prompts = {n: Path(hf_hub_download(m["id"], n, revision=m["revision"])).read_text(encoding="utf-8")
                   for n in ("system_prompt.txt", "user_prompt.txt")}
    else:
        model = AutoModelForImageTextToText.from_pretrained(m["id"], dtype=torch.bfloat16, device_map="cuda", **kw)
        prompts = {"user_prompt.txt": m["prompt"]}  # "<doclang>"
    return model.eval(), processor, prompts


def run_infer(key: str, run_dir: Path, run_id: str, cfg: dict, max_pages: int | None = None) -> dict:
    import torch
    from PIL import Image
    m = cfg["models"][key]
    run_dir = Path(run_dir)
    pages = read_jsonl(Page, run_dir / "pages.jsonl")[:max_pages]
    out = run_dir / "infer" / key
    (out / "raw").mkdir(parents=True, exist_ok=True)
    model, processor, prompts = _load(key, m)
    for n, t in prompts.items():
        _atomic(out / n, t)
    gc = model.generation_config.eos_token_id
    eos_ids = set(gc if isinstance(gc, list) else [gc])
    max_new = m["max_new_tokens"]
    done = 0
    for p in pages:
        meta_path = out / "raw" / f"{p.page_id}.json"
        if meta_path.exists():  # verified completion: meta is written last
            done += 1
            continue
        image = Image.open(run_dir / p.image_path).convert("RGB")
        if key == "soma":
            messages = [{"role": "system", "content": prompts["system_prompt.txt"]},
                        {"role": "user", "content": [{"type": "image", "image": image},
                                                     {"type": "text", "text": prompts["user_prompt.txt"]}]}]
            tmpl = dict(enable_thinking=False)
        else:
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                     {"type": "text", "text": prompts["user_prompt.txt"]}]}]
            tmpl = {}
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt", **tmpl)
        inputs = inputs.to(model.device, dtype=torch.bfloat16) if key != "soma" else inputs.to(model.device)
        t0 = time.time()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        latency = time.time() - t0
        gen = ids[0, inputs["input_ids"].shape[1]:]
        last = int(gen[-1]) if len(gen) else None
        stop = "eos" if last in eos_ids else ("length" if len(gen) >= max_new else "other")
        # Granite: DocLang tags are special tokens, so keep them. Soma: plain decode.
        text = processor.decode(gen, skip_special_tokens=(key == "soma"), clean_up_tokenization_spaces=False)
        if key != "soma":
            text = text.removesuffix(processor.tokenizer.eos_token)
        raw_rel = f"infer/{key}/raw/{p.page_id}.txt"
        _atomic(run_dir / raw_rel, text)
        _atomic(meta_path, json.dumps({
            "page_id": p.page_id, "model": key, "model_id": m["id"], "model_revision": m["revision"],
            "raw_path": raw_rel, "stop_reason": stop, "new_tokens": int(len(gen)),
            "latency_s": round(latency, 3), "raw_sha256": hashlib.sha256(text.encode()).hexdigest()}))
        done += 1
    metas = [json.loads((out / "raw" / f"{p.page_id}.json").read_text()) for p in pages
             if (out / "raw" / f"{p.page_id}.json").exists()]
    _atomic(out / "outputs.jsonl", "".join(json.dumps(x, sort_keys=True) + "\n" for x in metas))
    import transformers
    summary = {"pages": len(pages), "done": len(metas), "truncated": sum(x["stop_reason"] != "eos" for x in metas)}
    update_run(run_dir, run_id, status=f"infer-{key}", counts={f"infer_{key}": summary},
               models={key: {**m, "prompt_sha256": {n: hashlib.sha256(t.encode()).hexdigest() for n, t in prompts.items()}}},
               pins={"transformers": transformers.__version__, "torch": torch.__version__},
               resources={"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
               artifacts={f"infer_{key}": f"infer/{key}/outputs.jsonl"})
    return summary
