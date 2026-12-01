"""Modal wiring for soma-post-training. All real work runs here; local runs are unit tests only.

  modal run modal_app.py --stage prepare --max-pages 10          # CPU, milestone 1
  modal run modal_app.py --stage infer --model soma --confirm-paid   # H200, gated

Every invocation prints a dry-run plan first. GPU stages refuse to run without --confirm-paid.
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent / "src"))  # macOS can flag the editable .pth hidden, which Python skips
from soma_posttrain import cli
from soma_posttrain.schemas import load_yaml

HERE = Path(__file__).parent
CFG = load_yaml(HERE / "configs" / "pilot.yaml")  # in the container this resolves to /root/configs
M = CFG["modal"]
DATA = "/data"
REMOTE_CFG = ["--sources", "/root/configs/sources.yaml", "--config", "/root/configs/pilot.yaml", "--root", DATA]

app = modal.App(M["app"])
vol = modal.Volume.from_name(M["volume"], create_if_missing=True)
hf_secret = modal.Secret.from_name(os.environ.get("SOMA_HF_SECRET", M["hf_secret_default"]))

# Separate pins per image (keep in sync with pyproject.toml / uv.lock).
CPU_PINS = ["pymupdf==2.2", "pillow==13.0.0", "huggingface_hub==2.5.0", "pyyaml==6.0.4"]
GPU_PINS = ["torch==2.15.0", "torchvision==0.29.2", "transformers==5.23.0", "accelerate==1.16.0",
            "pillow==13.0.0", "huggingface_hub==2.5.0", "pyyaml==6.0.4"]


def _with_code(img: modal.Image) -> modal.Image:
    # add_local_* must come last (no copy=True) so code edits do not rebuild the pip layers
    return img.add_local_dir(str(HERE / "configs"), "/root/configs").add_local_python_source("soma_posttrain")


cpu_image = _with_code(modal.Image.debian_slim(python_version="3.12").uv_pip_install(*CPU_PINS))
# TODO: Granite throughput trials use a separately pinned vLLM image (transformers==5.23.0 backend, 3-token MTP).
gpu_image = _with_code(
    modal.Image.debian_slim(python_version="3.12").uv_pip_install(*GPU_PINS)
    .env({"HF_HOME": f"{DATA}/hf-cache"}))  # pinned weights cached on the Volume

_c, _g = M["cpu"], M["gpu"]


@app.function(image=cpu_image, volumes={DATA: vol}, secrets=[hf_secret],
              cpu=_c["cpu"], memory=_c["memory"], timeout=_c["timeout"])
def inventory_remote(run_id: str):
    cli.main(["inventory", "--run-id", run_id, *REMOTE_CFG])
    vol.commit()


@app.function(image=cpu_image, volumes={DATA: vol}, secrets=[hf_secret],
              cpu=_c["cpu"], memory=_c["memory"], timeout=_c["timeout"])
def prepare_remote(run_id: str, max_pages: int = 0):
    argv = ["prepare", "--run-id", run_id, *REMOTE_CFG] + (["--max-pages", str(max_pages)] if max_pages else [])
    cli.main(argv, on_shard=vol.commit)  # commit after every completed shard
    vol.commit()


@app.function(image=cpu_image, volumes={DATA: vol}, cpu=_c["cpu"], memory=_c["memory"], timeout=_c["timeout"])
def audit_remote(run_id: str) -> int:
    vol.reload()
    rc = cli.main(["audit-splits", "--run-id", run_id, *REMOTE_CFG])
    vol.commit()
    return rc


@app.function(image=gpu_image, volumes={DATA: vol}, secrets=[hf_secret], gpu=_g["gpu"],
              cpu=_g["cpu"], memory=_g["memory"], timeout=_g["timeout"])
def infer_remote(model: str, run_id: str, max_pages: int):
    vol.reload()
    cli.main(["infer", "--model", model, "--run-id", run_id, "--max-pages", str(max_pages), *REMOTE_CFG])
    vol.commit()


PLAN = {  # stage -> (function, resources, timeout_s, paid)
    "inventory": (inventory_remote, f"cpu={_c['cpu']} mem={_c['memory']}MiB", _c["timeout"], False),
    "prepare": (prepare_remote, f"cpu={_c['cpu']} mem={_c['memory']}MiB", _c["timeout"], False),
    "audit-splits": (audit_remote, f"cpu={_c['cpu']} mem={_c['memory']}MiB", _c["timeout"], False),
    "infer": (infer_remote, f"{_g['gpu']} cpu={_g['cpu']} mem={_g['memory']}MiB", _g["timeout"], True),
}


@app.local_entrypoint()
def main(stage: str, run_id: str = "", model: str = "", max_pages: int = 0,
         confirm_paid: bool = False, dry_run: bool = False):
    if stage not in PLAN:
        raise SystemExit(f"unknown stage {stage!r}; choose from {sorted(PLAN)}")
    fn, res, timeout, paid = PLAN[stage]
    cap = max_pages or (_g["max_pages"] if paid else 0)
    cost = f"<= ${timeout / 3600 * M['price_h200_16c_32gib_per_hr']:.2f} at timeout (H200+16c+32GiB ~ ${M['price_h200_16c_32gib_per_hr']}/hr)" if paid else "CPU only, not estimated"
    print(f"""--- dry-run plan ---
stage      : {stage}{' (' + model + ')' if model else ''}
run_id     : {run_id or '(new)'}
volume     : {M['volume']} -> {DATA}
resources  : {res}
timeout    : {timeout}s
shard cap  : {cap or 'none'} pages
est. cost  : {cost}
paid       : {paid}
--------------------""")
    if dry_run:
        return
    if paid and not confirm_paid:
        raise SystemExit("REFUSING: GPU stage is paid. Re-run with --confirm-paid to proceed.")
    if stage == "infer":
        if model not in ("granite", "soma") or not run_id:
            raise SystemExit("infer needs --model granite|soma and --run-id of a prepared run")
        infer_remote.remote(model, run_id, cap)
    elif stage == "audit-splits":
        if not run_id:
            raise SystemExit("audit-splits needs --run-id")
        rc = audit_remote.remote(run_id)
        if rc:
            raise SystemExit("audit found issues; see runs/<run_id>/audit.json on the Volume")
    else:
        rid = run_id or "m1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print("run_id =", rid)
        (inventory_remote if stage == "inventory" else prepare_remote).remote(rid, *([max_pages] if stage == "prepare" else []))
