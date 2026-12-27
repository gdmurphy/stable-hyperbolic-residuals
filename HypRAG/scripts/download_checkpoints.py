#!/usr/bin/env python3
"""Download the published Stage 1 checkpoints and verify them against the hub manifest.

    python scripts/download_checkpoints.py                      # all four, into ./checkpoints
    python scripts/download_checkpoints.py h756-lresnet --local_dir /data/ckpts

Each export lands in <local_dir>/<model>/ (e.g. checkpoints/h756-lresnet/) and its
pytorch_model.bin is checked against the SHA-256 in the repository's manifest.json.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from run_glue import MODEL_PROFILES  # noqa: E402

HUB_REPO = "zimplex/hyprag-attnres-checkpoints"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_artifact(manifest: dict, profile) -> dict:
    matches = [
        artifact
        for artifact in manifest["artifacts"]
        if artifact.get("stage") == 1
        and artifact.get("hidden_size") == profile.hidden_size
        and artifact.get("residual_type") == profile.residual_type
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one Stage 1 checkpoint for {profile.name} in {HUB_REPO}, found {len(matches)}")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help=f"any of {sorted(MODEL_PROFILES)} (default: all)")
    parser.add_argument("--local_dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--revision", default=None, help="hub revision (default: main)")
    args = parser.parse_args()
    unknown = sorted(set(args.models) - set(MODEL_PROFILES))
    if unknown:
        parser.error(f"unknown models {unknown}; choose from {sorted(MODEL_PROFILES)}")
    models = args.models or sorted(MODEL_PROFILES)

    staging = args.local_dir / ".hub"
    manifest_path = hf_hub_download(HUB_REPO, "manifest.json", revision=args.revision, local_dir=staging)
    manifest = json.loads(Path(manifest_path).read_text())

    ok = True
    for name in models:
        artifact = find_artifact(manifest, MODEL_PROFILES[name])
        target = args.local_dir / name
        expected = artifact["pytorch_model_bin_sha256"]
        if not (target / "pytorch_model.bin").is_file() or sha256(target / "pytorch_model.bin") != expected:
            subdir = artifact["hub_subdirectory"]
            snapshot_download(HUB_REPO, allow_patterns=[f"{subdir}/*"], revision=args.revision, local_dir=staging)
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(staging / subdir), str(target))
        match = sha256(target / "pytorch_model.bin") == expected
        ok &= match
        print(f"{name:22s} {target}  {'ok' if match else 'SHA-256 MISMATCH'}", flush=True)
    shutil.rmtree(staging, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
