from huggingface_hub import snapshot_download
from pathlib import Path

MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"
SAVE_DIR = Path("./models/bitnet")

SAVE_DIR.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id=MODEL_ID,
    local_dir=str(SAVE_DIR),
    local_dir_use_symlinks=False,  # makes a real copy
    allow_patterns=["*.safetensors","*.bin","*.json","*.model","tokenizer*","*.py"]
)
print(f">>> Done! Files saved to {SAVE_DIR}")
