"""
Download RETFound MAE natureCFP weights into models/.

RETFound weights are gated on HuggingFace. Before downloading:
1. Visit https://huggingface.co/YukunZhou/RETFound_mae_natureCFP and request access
2. huggingface-cli login --token YOUR_TOKEN
3. If HuggingFace is blocked, use: export HF_ENDPOINT=https://hf-mirror.com

Usage:
  uv run python models/download_retfound.py
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "YukunZhou/RETFound_mae_natureCFP"
FILENAME = "RETFound_mae_natureCFP.pth"
LOCAL_DIR = Path(__file__).resolve().parent


def main() -> None:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=str(LOCAL_DIR),
    )
    print(f"Downloaded to: {path}")


if __name__ == "__main__":
    main()
