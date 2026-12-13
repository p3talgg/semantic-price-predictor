"""Download only pinned model assets. No dataset access is needed."""

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    root = Path(os.getenv("MODELS", "artifacts/base"))
    manifest = json.loads(
        (Path(__file__).resolve().parent / "configs" / "models.json").read_text(encoding="utf8")
    )
    for name, spec in manifest.items():
        for filename, expected in spec["files"].items():
            path = root / name / filename
            if not path.exists() or digest(path) != expected:
                hf_hub_download(
                    repo_id=spec["repo"],
                    revision=spec["revision"],
                    filename=filename,
                    local_dir=root / name,
                    force_download=True,
                )
                if digest(path) != expected:
                    raise RuntimeError(f"Wrong SHA-256 for {path}")
            print(path, "OK", flush=True)


if __name__ == "__main__":
    main()
