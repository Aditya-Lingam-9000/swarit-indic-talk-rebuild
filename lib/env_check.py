# ---- environment check: fails fast with a clear message ----
import subprocess, urllib.request, torch
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "NONE")
try:
    urllib.request.urlopen("https://huggingface.co/api/models/Qwen/Qwen3-ASR-1.7B", timeout=10).read(100)
    print("Internet: OK")
except Exception as ex:
    raise SystemExit(f"Internet is OFF or blocked ({ex}). Turn on: right panel -> Session options -> Internet = On, then Run All again.")
if torch.cuda.device_count() == 0:
    raise SystemExit("No GPU. Right panel -> Session options -> Accelerator = GPU T4 x2 (or L4), then Run All again.")
print("environment OK")
