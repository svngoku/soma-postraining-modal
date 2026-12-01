"""Milestone 1 checks. The PDF is generated here (self-made, so rights-cleared)."""
import hashlib
import json
from pathlib import Path

import pymupdf
import pytest
import yaml

from soma_posttrain.audit import audit
from soma_posttrain.ingest import prepare
from soma_posttrain.schemas import Page, Source, read_jsonl, validate, write_jsonl

CFG = {"long_edge": 512, "workers": 2, "pages_per_shard": 2}


def make_pdf(path: Path, dot=False):
    doc = pymupdf.open()
    for i in range(3):
        p = doc.new_page(width=420, height=595)
        p.insert_text((40, 120), f"Page {i + 1}", fontsize=48)
        p.draw_rect(pymupdf.Rect(40, 200, 380, 320), fill=(0, 0, 0))
        p.insert_text((40, 500), "Lingala nzambe", fontsize=20)
        if i == 2:
            p.set_rotation(90)
        if dot and i == 0:
            p.draw_rect(pymupdf.Rect(400, 580, 404, 584), fill=(0, 0, 0))
    doc.save(path)
    doc.close()


def prep(tmp: Path, docs: list[dict], run="r1", cfg=CFG):
    """docs: dict(doc_id, work_id, split, file, [training_use, evidence])"""
    files = tmp / "files"
    files.mkdir(exist_ok=True)
    src = [{"work_id": d["work_id"], "doc_id": d["doc_id"], "source_uri": "u", "edition": "e",
            "rights_evidence_uri": d.get("evidence", "https://example.org/own-work"),
            "training_use": d.get("training_use", "approved"), "redistribution": "approved",
            "split": d["split"], "bucket_path": d["file"], "languages": ["ln"]} for d in docs]
    (tmp / "sources.yaml").write_text(yaml.safe_dump({"sources": src}))
    run_dir = tmp / "runs" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    prepare(run_dir, run, tmp / "sources.yaml", cfg, files)
    return run_dir, files


def codes(run_dir, files=None):
    return {f["code"] for f in audit(run_dir, files)}


def test_render_reproducible_and_ids_stable(tmp_path):
    (tmp_path / "files").mkdir()
    make_pdf(tmp_path / "files" / "a.pdf")
    doc = dict(doc_id="a", work_id="wa", split="dev", file="a.pdf")
    cfg = {**CFG, "long_edge": 1792}
    r1, _ = prep(tmp_path, [doc], "r1", cfg)
    r2, _ = prep(tmp_path, [doc], "r2", cfg)
    p1, p2 = read_jsonl(Page, r1 / "pages.jsonl"), read_jsonl(Page, r2 / "pages.jsonl")
    assert len(p1) == 3
    assert [p.image_sha256 for p in p1] == [p.image_sha256 for p in p2]
    assert [p.page_id for p in p1] == [p.page_id for p in p2] and len({p.page_id for p in p1}) == 3
    pdf_sha = hashlib.sha256((tmp_path / "files" / "a.pdf").read_bytes()).hexdigest()
    assert p1[0].page_id == hashlib.sha256(f"{pdf_sha}:0".encode()).hexdigest()[:16]
    for p in p1:
        assert max(p.width_px, p.height_px) == 1792
        assert hashlib.sha256((r1 / p.image_path).read_bytes()).hexdigest() == p.image_sha256
    # rotated page: recorded transform maps text-layer boxes inside the image
    rot = p1[2]
    assert rot.rotation == 90 and rot.width_px > rot.height_px
    a, b, c, d, e, f = rot.render_transform
    for x0, y0, x1, y1, *_ in json.loads((r1 / rot.text_layer_path).read_text())["words"]:
        for x, y in ((x0, y0), (x1, y1)):
            u, v = a * x + c * y + e, b * x + d * y + f
            assert -2 <= u <= rot.width_px + 2 and -2 <= v <= rot.height_px + 2


def test_manifest_validation_rejects_bad_records(tmp_path):
    good = dict(schema_version=1, work_id="w", doc_id="d", source_uri="u", edition="e", sha256="s",
                rights_evidence_uri="r", training_use="approved", redistribution="approved", split="dev")
    assert Source(**validate(Source, good))
    for drop in ("rights_evidence_uri", "sha256", "work_id"):
        bad = {k: v for k, v in good.items() if k != drop}
        with pytest.raises(ValueError, match="missing required"):
            validate(Source, bad)
    with pytest.raises(ValueError, match="training_use"):
        validate(Source, {**good, "training_use": "maybe"})
    with pytest.raises(ValueError, match="schema_version"):
        validate(Source, {**good, "schema_version": 2})
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({k: v for k, v in good.items() if k != "split"}) + "\n")
    with pytest.raises(ValueError, match="s.jsonl:1"):
        read_jsonl(Source, p)
    write_jsonl(p, [Source(**{k: v for k, v in good.items() if k != "schema_version"})])
    assert read_jsonl(Source, p)[0].doc_id == "d"


def test_audit_clean_run_has_no_findings(tmp_path):
    (tmp_path / "files").mkdir()
    make_pdf(tmp_path / "files" / "a.pdf")
    run_dir, files = prep(tmp_path, [dict(doc_id="a", work_id="wa", split="train", file="a.pdf")])
    assert audit(run_dir, files) == []


def test_audit_flags_missing_and_pending_rights(tmp_path):
    (tmp_path / "files").mkdir()
    make_pdf(tmp_path / "files" / "a.pdf")
    # pending source: never fetched or rendered, but flagged
    run_dir, files = prep(tmp_path, [dict(doc_id="a", work_id="wa", split="train", file="a.pdf"),
                                     dict(doc_id="b", work_id="wb", split="train", file="b.pdf",
                                          training_use="pending", evidence="")])
    assert {"rights_pending", "rights_missing_evidence", "train_not_approved"} <= codes(run_dir, files)
    assert not any(p.doc_id == "b" for p in read_jsonl(Page, run_dir / "pages.jsonl"))
    # page whose doc has no source record at all
    srcs = [s for s in read_jsonl(Source, run_dir / "sources.jsonl") if s.doc_id != "a"]
    write_jsonl(run_dir / "sources.jsonl", srcs)
    assert "rights_missing_record" in codes(run_dir, files)


def test_audit_flags_changed_hash(tmp_path):
    (tmp_path / "files").mkdir()
    make_pdf(tmp_path / "files" / "a.pdf")
    run_dir, files = prep(tmp_path, [dict(doc_id="a", work_id="wa", split="dev", file="a.pdf")])
    assert "source_hash_changed" not in codes(run_dir, files)
    with open(files / "a.pdf", "ab") as f:
        f.write(b"\n% tampered")
    assert "source_hash_changed" in codes(run_dir, files)
    with pytest.raises(RuntimeError, match="hash changed"):  # re-prepare refuses a stale frozen manifest
        prep(tmp_path, [dict(doc_id="a", work_id="wa", split="dev", file="a.pdf")])


def test_audit_flags_cross_split_work_and_duplicate_images(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    make_pdf(files / "a.pdf")
    (files / "a_copy.pdf").write_bytes((files / "a.pdf").read_bytes())  # alternate scan: same work, byte-identical pages
    make_pdf(files / "v.pdf", dot=True)  # different work, near-identical page 1
    run_dir, f = prep(tmp_path, [
        dict(doc_id="a", work_id="w1", split="dev", file="a.pdf"),
        dict(doc_id="a2", work_id="w1", split="train", file="a_copy.pdf"),
        dict(doc_id="v", work_id="w2", split="blind", file="v.pdf")])
    found = audit(run_dir, f)
    c = {x["code"] for x in found}
    assert {"work_in_multiple_splits", "image_identical_across_splits", "image_near_duplicate_across_splits"} <= c
    assert next(x for x in found if x["code"] == "work_in_multiple_splits")["work_id"] == "w1"
