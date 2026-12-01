# Swarit Indic Talk - step 01: fetch release weights + upstream configs/tokenizers into this kernel's output.
# Later kernels mount this output via kernel_sources, so the 14.3 GB file is downloaded only once.
import hashlib, json, os, shutil, subprocess, sys, time

OUT = "/kaggle/working"
REL = "VectorNotion/swarit-indic-talk"
EXPECTED_SHA = "374f556fd18c403b078bddaf6c6b2bb18fcac260b85d7f7a038cd0f947a281f6"

def sh(c):
    print("$", c); print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-3000:])

sh("df -h /kaggle/working /tmp | cat; nproc; free -g")
sh("pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate|bitsandbytes|peft|safetensors|huggingface.hub|gradio|librosa|soundfile) '")

from huggingface_hub import hf_hub_download, snapshot_download

t = time.time()
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
rel_dir = f"{OUT}/swarit"
snapshot_download(REL, local_dir=rel_dir, allow_patterns=["*.safetensors", "manifest.json", "README.md", "LICENSE", "LICENSES/*"])
print("download s:", round(time.time() - t))
sh(f"ls -la {rel_dir} {rel_dir}/LICENSES")
shutil.rmtree(f"{rel_dir}/.cache", ignore_errors=True)

t = time.time()
h = hashlib.sha256()
with open(f"{rel_dir}/swarit-indic-talk-v1.safetensors", "rb") as f:
    for chunk in iter(lambda: f.read(64 << 20), b""):
        h.update(chunk)
sha = h.hexdigest()
print("sha256:", sha, "OK" if sha == EXPECTED_SHA else "MISMATCH", "hash s:", round(time.time() - t))

# upstream small files only (no weights)
UP = {
    "Qwen/Qwen3-ASR-1.7B": "asr",
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base": "tts",
    "google/gemma-4-E4B-it": "gemma",
    "facebook/wav2vec2-xls-r-300m": "w2v",
    "joeddav/xlm-roberta-large-xnli": "xlmr",
}
for repo, d in UP.items():
    p = snapshot_download(repo, local_dir=f"{OUT}/upstream/{d}",
                          ignore_patterns=["*.safetensors", "*.bin", "*.h5", "*.msgpack", "*.onnx", "*.pt", "*.ckpt"])
    shutil.rmtree(f"{OUT}/upstream/{d}/.cache", ignore_errors=True)
sh(f"find {OUT}/upstream -type f | sort; du -sh {OUT}/*")
json.dump({"sha256": sha, "ok": sha == EXPECTED_SHA}, open(f"{OUT}/fetch_status.json", "w"))
print("DONE")
