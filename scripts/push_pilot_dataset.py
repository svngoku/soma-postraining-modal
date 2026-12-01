"""Bundle Soma + Granite endpoint outputs for the Benin pilot pages into an ImageFolder dataset and push it to the Hub.

  uv run python scripts/push_pilot_dataset.py                       # private, Svngoku/soma-granite-benin-pilot
  uv run python scripts/push_pilot_dataset.py --repo X/Y --public

Source: Smithsonian CC0 edition of the 1900 Benin catalog (redistribution approved in configs/sources.yaml).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pymupdf
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from soma_posttrain.render import render_page  # noqa: E402  same render the endpoints received
from soma_posttrain.schemas import load_yaml  # noqa: E402

CARD = """---
license: cc0-1.0
task_categories: [image-to-text]
tags: [ocr, document-parsing, soma, granite-docling]
---
# Soma vs Granite Docling: Benin catalog pilot

Raw outputs of **AminiTech/Soma-1X-lite** and **ibm-granite/granite-docling-v2-2b** (vLLM endpoints on Modal, temperature 0,
native prompts) on pages of *Antique Works of Art from Benin* (1900, Smithsonian Libraries CC0 edition).

Columns: `image` (rendered page, 1792 px long edge), `page_index` (0-based), `text_layer` (PDF text layer, old OCR),
`soma_output` / `granite_output` (raw model text; Granite keeps DocLang special tokens), `*_meta` (finish reason,
usage, latency, model revision, serving stack). Unreviewed model output: not gold labels.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Svngoku/soma-granite-benin-pilot")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="stage data/hf_pilot only, no upload")
    ap.add_argument("--pdf", default=str(ROOT / "data/src/benin.pdf"))
    a = ap.parse_args()

    long_edge = load_yaml(ROOT / "configs/pilot.yaml")["render"]["long_edge"]
    outs = {m: ROOT / f"data/{m}_out" for m in ("soma", "granite")}
    pages = sorted({int(m.group(1)) for d in outs.values() if d.exists()
                    for f in d.glob("p*.txt") if (m := re.fullmatch(r"p(\d+)\.txt", f.name))})
    if not pages:
        sys.exit("no data/{soma,granite}_out/p<N>.txt outputs found")

    stage = ROOT / "data/hf_pilot"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "data").mkdir(parents=True)
    doc = pymupdf.open(a.pdf)
    rows = []
    for p in pages:
        name = f"p{p:04d}.png"  # ImageFolder: relative to metadata.jsonl
        img = render_page(doc[p], long_edge)[0]
        (stage / "data" / name).write_bytes(img)
        row = {"file_name": name, "page_index": p, "text_layer": doc[p].get_text()}
        for m, d in outs.items():
            t, meta = d / f"p{p}.txt", d / f"p{p}.meta.json"
            row[f"{m}_output"] = t.read_text(encoding="utf-8") if t.exists() else None
            row[f"{m}_meta"] = meta.read_text() if meta.exists() else None
        rows.append(row)
    (stage / "data/metadata.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (stage / "README.md").write_text(CARD)

    missing = [r["page_index"] for r in rows if not (r["soma_output"] and r["granite_output"])]
    print(f"pages={pages} missing_one_model={missing} -> {a.repo} ({'public' if a.public else 'private'})")
    if a.dry_run:
        return
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(stage),
                      commit_message=f"pilot outputs for pages {pages}")
    print(f"https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
