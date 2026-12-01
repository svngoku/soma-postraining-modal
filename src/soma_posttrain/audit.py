"""Split-leakage and rights audit over a frozen run (sources.jsonl + pages.jsonl)."""
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .schemas import Page, Source, read_jsonl, sha256_file

NEAR_BITS = 4  # max dhash Hamming distance (of 64) to call two images near-duplicates


def dhash(path) -> int:
    im = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    px = list(im.tobytes())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def audit(run_dir: Path, files_dir: Path | None = None) -> list[dict]:
    run_dir = Path(run_dir)
    sources = read_jsonl(Source, run_dir / "sources.jsonl")
    pages = read_jsonl(Page, run_dir / "pages.jsonl")
    by_doc = {s.doc_id: s for s in sources}
    f = []

    def flag(code, **kw):
        f.append({"code": code, **kw})

    # rights
    for s in sources:
        if not s.rights_evidence_uri:
            flag("rights_missing_evidence", doc_id=s.doc_id)
        if "pending" in (s.training_use, s.redistribution):
            flag("rights_pending", doc_id=s.doc_id, training_use=s.training_use, redistribution=s.redistribution)
        if s.split == "train" and s.training_use != "approved":
            flag("train_not_approved", doc_id=s.doc_id, training_use=s.training_use)
    for d in sorted({p.doc_id for p in pages} - by_doc.keys()):
        flag("rights_missing_record", doc_id=d)
    for p in pages:
        s = by_doc.get(p.doc_id)
        if s and s.split != p.split:
            flag("split_mismatch", page_id=p.page_id, page_split=p.split, source_split=s.split)

    # changed hashes vs frozen manifest
    for s in sources:
        if s.training_use == "approved" and not s.sha256:
            flag("hash_not_frozen", doc_id=s.doc_id)
        if files_dir and s.sha256 and s.file_path:
            fp = Path(files_dir) / s.file_path
            if not fp.exists():
                flag("source_file_missing", doc_id=s.doc_id, path=s.file_path)
            elif sha256_file(fp) != s.sha256:
                flag("source_hash_changed", doc_id=s.doc_id, path=s.file_path)
    for p in pages:
        ip = run_dir / p.image_path
        if not ip.exists():
            flag("image_missing", page_id=p.page_id)
        elif sha256_file(ip) != p.image_sha256:
            flag("image_hash_changed", page_id=p.page_id)

    # same work in several splits
    splits_by_work = defaultdict(set)
    for s in sources:
        splits_by_work[s.work_id].add(s.split)
    for w, sp in sorted(splits_by_work.items()):
        if len(sp) > 1:
            flag("work_in_multiple_splits", work_id=w, splits=sorted(sp))

    # byte-identical and near-duplicate images across splits
    live = [p for p in pages if (run_dir / p.image_path).exists()]
    by_sha = defaultdict(list)
    for p in live:
        by_sha[p.image_sha256].append(p)
    for sha, ps in by_sha.items():
        if len({p.split for p in ps}) > 1:
            flag("image_identical_across_splits", image_sha256=sha, pages=sorted(p.page_id for p in ps))
    hashes = [(p, dhash(run_dir / p.image_path)) for p in live]
    # ponytail: O(n^2) pairwise scan; fine for <=~5k pages, switch to a BK-tree/LSH beyond that
    for i, (p, hp) in enumerate(hashes):
        for q, hq in hashes[i + 1:]:
            if p.split != q.split and p.image_sha256 != q.image_sha256 and (hp ^ hq).bit_count() <= NEAR_BITS:
                flag("image_near_duplicate_across_splits", pages=sorted([p.page_id, q.page_id]),
                     distance=(hp ^ hq).bit_count())
    (run_dir / "audit.json").write_text(json.dumps(f, indent=2, sort_keys=True))
    return f
