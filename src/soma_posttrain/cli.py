"""soma-posttrain CLI. modal_app.py calls main(argv) so local and Modal runs share one code path."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(a):
    rid = a.run_id or "m1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = Path(a.root) / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    print(f"run_id={rid} run_dir={d}")
    return rid, d


def cmd_inventory(a):
    from .ingest import inventory
    from .schemas import load_yaml
    rid, d = _run(a)
    bucket = a.bucket or load_yaml(a.sources)["bucket"]
    rows = inventory(bucket, a.prefix, a.sources, d / "inventory.jsonl")
    tally = {}
    for r in rows:
        tally[r["training_use"]] = tally.get(r["training_use"], 0) + 1
    print(json.dumps({"objects": len(rows), "by_rights": tally}))


def cmd_prepare(a):
    from .ingest import prepare
    from .schemas import load_yaml
    rid, d = _run(a)
    files = Path(a.local_dir) if a.local_dir else Path(a.root) / "sources"
    res = prepare(d, rid, a.sources, load_yaml(a.config)["render"], files,
                  bucket=None if a.local_dir else a.bucket, max_pages=a.max_pages, on_shard=a.on_shard)
    print(json.dumps(res))


def cmd_audit(a):
    from .audit import audit
    d = Path(a.root) / "runs" / a.run_id
    files = Path(a.files_dir) if a.files_dir else Path(a.root) / "sources"
    findings = audit(d, files)
    for f in findings:
        print(json.dumps(f, sort_keys=True))
    print(f"{len(findings)} finding(s)")
    return 1 if findings else 0


def cmd_infer(a):
    from .infer import run_infer
    from .schemas import load_yaml
    rid, d = _run(a)
    print(json.dumps(run_infer(a.model, d, rid, load_yaml(a.config), a.max_pages)))


def build_parser():
    p = argparse.ArgumentParser(prog="soma-posttrain")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, run_required=False):
        sp.add_argument("--root", default="data", help="data root (Modal: /data)")
        sp.add_argument("--run-id", required=run_required, help="run id (default: m1-<utc timestamp>)")
        sp.add_argument("--sources", default="configs/sources.yaml")
        sp.add_argument("--config", default="configs/pilot.yaml")

    s = sub.add_parser("inventory", help="list bucket objects tagged with rights status")
    common(s)
    s.add_argument("--bucket")
    s.add_argument("--prefix")
    s.set_defaults(fn=cmd_inventory)

    s = sub.add_parser("prepare", help="freeze approved sources and render pages")
    common(s)
    s.add_argument("--bucket")
    s.add_argument("--local-dir", help="read source PDFs from here instead of the bucket")
    s.add_argument("--max-pages", type=int)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("audit-splits", help="rights, hash and cross-split leakage audit; exit 1 on findings")
    common(s, run_required=True)
    s.add_argument("--files-dir")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("infer", help="GPU: run granite|soma on a prepared run's pages")
    common(s, run_required=True)
    s.add_argument("--model", choices=["granite", "soma"], required=True)
    s.add_argument("--max-pages", type=int)
    s.set_defaults(fn=cmd_infer)
    return p


def main(argv=None, on_shard=None) -> int:
    a = build_parser().parse_args(argv)
    a.on_shard = on_shard
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
