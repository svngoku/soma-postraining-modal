"""PDF page -> RGB PNG at a fixed long edge, plus PDF text layer. Process workers, one shard = page range."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from .schemas import Page, read_jsonl, write_jsonl

RENDER_VERSION = 1


def page_id(pdf_sha256: str, page_index: int) -> str:
    return hashlib.sha256(f"{pdf_sha256}:{page_index}".encode()).hexdigest()[:16]


def render_key(long_edge: int) -> str:
    """Cache key part: render config + renderer version. Changing either invalidates cached images."""
    cfg = {"v": RENDER_VERSION, "long_edge": long_edge, "fmt": "png-rgb", "pymupdf": pymupdf.VersionBind}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def render_page(page: pymupdf.Page, long_edge: int):
    """Returns (png_bytes, width, height, transform, words).
    transform = page.rotation_matrix * scale: maps MuPDF page space (what get_text returns) to pixels."""
    scale = long_edge / max(page.rect.width, page.rect.height)  # page.rect is already rotated
    mat = pymupdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
    tr = page.rotation_matrix * mat
    words = [list(w) for w in page.get_text("words")]  # x0,y0,x1,y1,text,block,line,word
    return pix.tobytes("png"), pix.width, pix.height, [float(x) for x in tr], words


def _shard_path(run_dir, doc_id, start, end):
    return Path(run_dir) / "shards" / f"{doc_id}-{start:05d}-{end:05d}.jsonl"


def _verified(shard: Path, run_dir: Path) -> bool:
    """A shard is complete if its jsonl exists and every image matches its recorded sha."""
    if not shard.exists():
        return False
    try:
        pages = read_jsonl(Page, shard)
        return all((run_dir / p.image_path).exists() and
                   hashlib.sha256((run_dir / p.image_path).read_bytes()).hexdigest() == p.image_sha256
                   for p in pages)
    except ValueError:
        return False


def render_shard(a: dict) -> str:
    run_dir = Path(a["run_dir"])
    shard = _shard_path(run_dir, a["doc_id"], a["start"], a["end"])
    if _verified(shard, run_dir):
        return str(shard)
    key = render_key(a["long_edge"])
    pages = []
    with pymupdf.open(a["pdf"]) as doc:
        for i in range(a["start"], a["end"]):
            png, w, h, tr, words = render_page(doc[i], a["long_edge"])
            pid = page_id(a["pdf_sha256"], i)
            rel = f"images/{pid}-{key}.png"
            (run_dir / "images").mkdir(parents=True, exist_ok=True)
            tmp = run_dir / (rel + f".tmp{os.getpid()}")
            tmp.write_bytes(png)
            os.replace(tmp, run_dir / rel)
            tl = None
            if words:
                tl = f"text_layer/{pid}.json"
                (run_dir / "text_layer").mkdir(exist_ok=True)
                (run_dir / tl).write_text(json.dumps({"words": words}, ensure_ascii=False))
            pages.append(Page(
                page_id=pid, doc_id=a["doc_id"], page_index=i, image_path=rel,
                image_sha256=hashlib.sha256(png).hexdigest(), width_px=w, height_px=h,
                render_transform=tr, language_tags=a["languages"], page_tags=[],
                text_layer_status="present" if words else "absent",  # present != trusted: compare to image before use
                split=a["split"], rotation=doc[i].rotation, text_layer_path=tl,
                cache_key=f"{pid}-{key}"))
    write_jsonl(shard, pages)
    return str(shard)


def render_pdf(pdf, pdf_sha256, doc_id, split, languages, run_dir, long_edge, start, end,
               pages_per_shard=8, workers=8, on_shard=None) -> list:
    """Render pages [start,end) in process workers; returns Page records in page order."""
    jobs = [dict(pdf=str(pdf), pdf_sha256=pdf_sha256, doc_id=doc_id, split=split, languages=languages,
                 run_dir=str(run_dir), long_edge=long_edge, start=s, end=min(s + pages_per_shard, end))
            for s in range(start, end, pages_per_shard)]
    pages = []

    def collect(shards):
        for shard in shards:  # job order is preserved => deterministic output
            pages.extend(read_jsonl(Page, shard))
            if on_shard:
                on_shard()

    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            collect(ex.map(render_shard, jobs))
    except (PermissionError, NotImplementedError):  # no POSIX semaphores (e.g. restricted sandbox): run serially
        print("warning: process pool unavailable, rendering serially")
        collect(map(render_shard, jobs))
    return pages
