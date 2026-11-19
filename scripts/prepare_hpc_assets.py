#!/usr/bin/env python3
"""Pre-download Book 01 & Book 02 PDFs and cache `meta-llama/Llama-3.2-1B`
on an internet-enabled login node so GPU compute nodes can run with `--local-files-only`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_eval import download_books


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-fetch books and Llama-3.2-1B into local cache.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--skip-books", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    if not args.skip_books:
        print("[prep] Downloading Book 01 & Book 02 PDFs...", flush=True)
        paths = download_books(args.data_dir)
        for name, path in paths.items():
            print(f"  {name}: {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)

    if not args.skip_model:
        from huggingface_hub import get_token, snapshot_download

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
        if not token:
            raise RuntimeError(
                "No HF_TOKEN found. Export HF_TOKEN=<your_token> or run `huggingface-cli login` first."
            )
        print("[prep] Caching meta-llama/Llama-3.2-1B weights...", flush=True)
        local_dir = snapshot_download(
            repo_id="meta-llama/Llama-3.2-1B",
            token=token,
            ignore_patterns=["original/*"],
        )
        print(f"  cached Llama-3.2-1B at: {local_dir}", flush=True)


if __name__ == "__main__":
    main()
