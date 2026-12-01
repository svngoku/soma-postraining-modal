"""Versioned JSONL records (plan: Data contracts). All paths are relative to the run/dataset root."""
import dataclasses as dc
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1
RIGHTS = {"approved", "pending", "rejected"}
SPLITS = {"dev", "train", "blind"}
REVIEW = {"pending", "accepted", "rejected"}


@dataclass
class Source:
    work_id: str
    doc_id: str
    source_uri: str
    edition: str
    sha256: str
    rights_evidence_uri: str
    training_use: str  # approved | pending | rejected
    redistribution: str
    split: str
    file_path: str | None = None  # frozen file, relative to the sources dir


@dataclass
class Page:
    page_id: str
    doc_id: str
    page_index: int  # 0-based
    image_path: str
    image_sha256: str
    width_px: int
    height_px: int
    render_transform: list  # 6 floats: MuPDF page space (y down, unrotated) -> pixels
    language_tags: list
    page_tags: list
    text_layer_status: str  # present | absent
    split: str
    rotation: int = 0
    text_layer_path: str | None = None
    cache_key: str | None = None


@dataclass
class Block:
    block_id: str
    label: str
    box: list  # [x0,y0,x1,y1]
    order: int  # 0-based
    payload: dict


@dataclass
class Label:
    page_id: str
    label_id: str
    kind: str  # teacher | gold
    review_status: str  # pending | accepted | rejected
    raw_path: str | None = None
    canonical_path: str | None = None
    soma_target_path: str | None = None
    model_revision: str | None = None
    evidence: str | None = None
    reason_codes: list = field(default_factory=list)


@dataclass
class Run:
    run_id: str
    status: str
    inputs: dict  # manifest name -> sha256
    models: dict  # model/prompt revisions
    pins: dict  # image + dependency pins
    seed: int
    resources: dict
    counts: dict
    metrics: dict
    artifacts: dict


_ENUMS = {"training_use": RIGHTS, "redistribution": RIGHTS, "split": SPLITS, "review_status": REVIEW,
          "kind": {"teacher", "gold"}}


def validate(cls, d: dict) -> dict:
    """Reject missing required fields, unknown fields, wrong schema_version, bad enum values."""
    d = dict(d)
    ver = d.pop("schema_version", None)
    if ver != SCHEMA_VERSION:
        raise ValueError(f"{cls.__name__}: schema_version {ver!r} != {SCHEMA_VERSION}")
    fields = {f.name: f for f in dc.fields(cls)}
    required = {n for n, f in fields.items() if f.default is dc.MISSING and f.default_factory is dc.MISSING}
    if missing := required - d.keys():
        raise ValueError(f"{cls.__name__}: missing required fields {sorted(missing)}")
    if unknown := d.keys() - fields.keys():
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    for k, allowed in _ENUMS.items():
        if k in d and d[k] not in allowed:
            raise ValueError(f"{cls.__name__}.{k}={d[k]!r} not in {sorted(allowed)}")
    if cls is Block and not (isinstance(d["box"], list) and len(d["box"]) == 4):
        raise ValueError("Block.box must be [x0,y0,x1,y1]")
    return d


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, records) -> str:
    """Atomic write (tmp + rename). Returns sha256 of the file."""
    import hashlib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in records:
        d = dc.asdict(r)
        validate(type(r), {"schema_version": SCHEMA_VERSION, **d})
        lines.append(json.dumps({"schema_version": SCHEMA_VERSION, **d}, sort_keys=True, ensure_ascii=False))
    data = ("\n".join(lines) + ("\n" if lines else "")).encode()
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def read_jsonl(cls, path) -> list:
    out = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(cls(**validate(cls, json.loads(line))))
            except ValueError as e:
                raise ValueError(f"{path}:{i}: {e}") from None
    return out


def update_run(run_dir, run_id: str, **updates) -> Run:
    """Read-modify-write run.json; dict fields are merged, scalars replaced."""
    p = Path(run_dir) / "run.json"
    cur = dc.asdict(Run(run_id, "running", {}, {}, {}, 42, {}, {}, {}, {}))
    if p.exists():
        cur = {**cur, **{k: v for k, v in json.loads(p.read_text()).items() if k != "schema_version"}}
    for k, v in updates.items():
        cur[k] = {**cur[k], **v} if isinstance(v, dict) else v
    run = Run(**cur)
    tmp = p.with_name("run.json.tmp")
    tmp.write_text(json.dumps({"schema_version": SCHEMA_VERSION, **dc.asdict(run)}, indent=2, sort_keys=True))
    os.replace(tmp, p)
    return run
