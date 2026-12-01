"""Inventory the HF bucket, freeze approved sources (sha256), render them."""
import json
from pathlib import Path

import pymupdf

from .render import render_pdf
from .schemas import Source, load_yaml, read_jsonl, sha256_file, update_run, write_jsonl


def inventory(bucket: str, prefix: str | None, sources_yaml, out: Path) -> list[dict]:
    """List bucket objects and tag each with its rights status from the allowlist."""
    from huggingface_hub import list_bucket_tree
    by_path = {s["bucket_path"]: s for s in load_yaml(sources_yaml)["sources"]}
    rows = []
    for e in list_bucket_tree(bucket, prefix, recursive=True):
        if getattr(e, "type", None) != "file":
            continue
        s = by_path.get(e.path)
        rows.append({"path": e.path, "size": e.size, "xet_hash": e.xet_hash,
                     "doc_id": s["doc_id"] if s else None,
                     "training_use": s["training_use"] if s else "unlisted"})
    rows.sort(key=lambda r: r["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return rows


def prepare(run_dir: Path, run_id: str, sources_yaml, render_cfg: dict, files_dir: Path,
            bucket: str | None = None, max_pages: int | None = None, on_shard=None) -> dict:
    """Freeze + render approved sources. Pending/rejected sources are recorded but never fetched."""
    files_dir = Path(files_dir)
    cfg = load_yaml(sources_yaml)
    bucket = bucket or cfg.get("bucket")
    frozen_path = run_dir / "sources.jsonl"
    prev = {s.doc_id: s for s in read_jsonl(Source, frozen_path)} if frozen_path.exists() else {}
    sources, pages, skipped, budget = [], [], [], max_pages
    for s in cfg["sources"]:
        rec = dict(work_id=s["work_id"], doc_id=s["doc_id"], source_uri=s["source_uri"], edition=s["edition"],
                   sha256="", rights_evidence_uri=s.get("rights_evidence_uri", ""),
                   training_use=s["training_use"], redistribution=s["redistribution"],
                   split=s["split"], file_path=s["bucket_path"])
        if s["training_use"] != "approved":
            skipped.append(s["doc_id"])
            sources.append(Source(**rec))
            continue
        f = files_dir / s["bucket_path"]
        if not f.exists():
            if not bucket:
                raise FileNotFoundError(f"{f} missing and no bucket configured")
            from huggingface_hub import download_bucket_files
            f.parent.mkdir(parents=True, exist_ok=True)
            download_bucket_files(bucket, files=[(s["bucket_path"], str(f))], raise_on_missing_files=True)
        rec["sha256"] = sha256_file(f)
        if s["doc_id"] in prev and prev[s["doc_id"]].sha256 not in ("", rec["sha256"]):
            raise RuntimeError(f"{s['doc_id']}: source hash changed vs frozen manifest "
                               f"({prev[s['doc_id']].sha256[:12]} -> {rec['sha256'][:12]}); use a new run id")
        sources.append(Source(**rec))
        with pymupdf.open(f) as d:
            n = d.page_count
        end = n if budget is None else min(n, budget)
        if end > 0:
            pages += render_pdf(f, rec["sha256"], s["doc_id"], s["split"], s.get("languages", []), run_dir,
                                render_cfg["long_edge"], 0, end, render_cfg.get("pages_per_shard", 8),
                                render_cfg.get("workers", 8), on_shard)
        if budget is not None:
            budget -= end
    h_src = write_jsonl(frozen_path, sources)
    h_pg = write_jsonl(run_dir / "pages.jsonl", pages)
    counts = {"sources": len(sources), "pages": len(pages), "skipped_not_approved": len(skipped)}
    update_run(run_dir, run_id, status="prepared", inputs={"sources.jsonl": h_src, "pages.jsonl": h_pg},
               counts=counts, pins={"render": render_cfg}, artifacts={"pages": "pages.jsonl", "sources": "sources.jsonl"})
    return {**counts, "skipped": skipped}
