"""Publish deploy/space/ to a Hugging Face Space under the logged-in account, then wait for it to run.

Requires a prior `huggingface_hub.login()` with a WRITE token (done by the owner, never by a script).
Writes reports/deployment.json with the URL; "verified" becomes true only when the Space reports RUNNING.

    python scripts/publish_space.py [--name CoralVision-AI]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SPACE_DIR = ROOT / "deploy" / "space"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="CoralVision-AI")
    ap.add_argument("--timeout-min", type=float, default=25)
    args = ap.parse_args()
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    url = f"https://huggingface.co/spaces/{repo_id}"
    print("publishing to", url)
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True, private=False)
    api.upload_folder(folder_path=str(SPACE_DIR), repo_id=repo_id, repo_type="space",
                      commit_message="CoralVision AI: app, ResNet34-U-Net checkpoint, samples")
    print("uploaded; waiting for build ...")
    stage, t0 = None, time.time()
    while time.time() - t0 < args.timeout_min * 60:
        rt = api.get_space_runtime(repo_id)
        if rt.stage != stage:
            stage = rt.stage
            print(f"[{(time.time() - t0) / 60:4.1f} min] stage: {stage}")
        if stage in ("RUNNING", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
            break
        time.sleep(20)
    rec = {"url": url, "repo_id": repo_id, "stage": stage, "verified": stage == "RUNNING",
           "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (ROOT / "reports" / "deployment.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    return 0 if stage == "RUNNING" else 1


if __name__ == "__main__":
    raise SystemExit(main())
