# Swarit Indic Talk - step 02: Gemma 4 E4B response model probe.
# 1) work out the custom INT4 per-layer-embedding (PLE) packing by comparing with upstream rows (range requests, KBs only)
# 2) load NF4 base linears with transformers + bitsandbytes, plug in a custom INT4 PLE module
# 3) attach the unmerged LoRA with forward hooks at several scales, compare perplexity + sample replies
import glob, json, math, os, struct, subprocess, sys, time, urllib.request

def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print("$", c, "\n", (r.stdout + r.stderr)[-2500:], flush=True)

sh("nvidia-smi --query-gpu=name,memory.total --format=csv; pip install -q -U bitsandbytes 2>&1 | tail -2; "
   "pip list 2>/dev/null | grep -iE '^(torch|transformers|bitsandbytes|peft|accelerate) '")

import torch, torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UPG = os.path.dirname(glob.glob("/kaggle/input/**/upstream/gemma/config.json", recursive=True)[0])
print("weights:", SW, "\nupstream gemma:", UPG, flush=True)
f = safe_open(SW, "pt", device="cpu")
P = "response.model.language_model."
RESULTS = {}

# ---------------- 1. PLE calibration ----------------
URL = "https://huggingface.co/google/gemma-4-E4B-it/resolve/main/model.safetensors"
def rng(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req).read()
N = struct.unpack("<Q", rng(0, 7))[0]
hdr = json.loads(rng(8, 8 + N - 1))
e = hdr["model.language_model.embed_tokens_per_layer.weight"]
print("upstream PLE:", e["dtype"], e["shape"], flush=True)
ROW = e["shape"][1] * 2
base = 8 + N + e["data_offsets"][0]
ids = [2, 106, 1000, 4567, 9999, 20000, 50000, 123456, 200001, 262000]
up = torch.stack([torch.frombuffer(bytearray(rng(base + i * ROW, base + (i + 1) * ROW - 1)), dtype=torch.bfloat16).float() for i in ids])

packed = f.get_slice(P + "embed_tokens_per_layer.packed")
scales = f.get_slice(P + "embed_tokens_per_layer.scales")
embed_scale = f.get_tensor(P + "embed_tokens_per_layer.embed_scale").float().item()
pk = torch.stack([packed[i] for i in ids]).to(torch.int16)   # [n,5376]
sc = torch.stack([scales[i] for i in ids]).float()           # [n,42]
print("embed_scale stored:", embed_scale, "| packed sample:", pk[0, :8].tolist(), "| scales sample:", sc[0, :4].tolist(), flush=True)

def unpack(p, order):
    lo, hi = p & 15, (p >> 4) & 15
    if order == "lohi": return torch.stack([lo, hi], -1).reshape(p.shape[0], -1)
    if order == "hilo": return torch.stack([hi, lo], -1).reshape(p.shape[0], -1)
    if order == "planar_lohi": return torch.cat([lo, hi], -1)
    if order == "planar_hilo": return torch.cat([hi, lo], -1)
def center(q, mode):
    if mode == "off8": return q.float() - 8
    if mode == "twos": return torch.where(q >= 8, q - 16, q).float()
    if mode == "off7.5": return q.float() - 7.5
best = None
for order in ["lohi", "hilo", "planar_lohi", "planar_hilo"]:
    for mode in ["off8", "twos", "off7.5"]:
        d = (center(unpack(pk, order), mode).reshape(len(ids), 42, 256) * sc[:, :, None]).reshape(len(ids), -1)
        x, y = d.flatten(), up.flatten()
        corr = torch.corrcoef(torch.stack([x, y]))[0, 1].item()
        ratio = (x @ y / (x @ x)).item()
        rel = ((ratio * x - y).norm() / y.norm()).item()
        print(f"PLE variant {order:12s} {mode:6s} corr={corr:.4f} lsq_ratio={ratio:.4f} rel_err={rel:.4f}", flush=True)
        if best is None or corr > best[0]: best = (corr, order, mode, ratio, rel)
print("BEST PLE:", best, flush=True)
RESULTS["ple"] = dict(corr=best[0], order=best[1], mode=best[2], ratio=best[3], rel_err=best[4], embed_scale=embed_scale)

# ---------------- 2. build text-only checkpoint ----------------
OUT = "/tmp/gemma_text"; os.makedirs(OUT, exist_ok=True)
cfg = json.load(open(f"{UPG}/config.json"))["text_config"]
cfg.update(model_type="gemma4_text", architectures=["Gemma4ForCausalLM"], vocab_size_per_layer_input=1, torch_dtype="float32")
cfg["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                              "bnb_4bit_use_double_quant": True, "bnb_4bit_quant_storage": "uint8",
                              "bnb_4bit_compute_dtype": "float32"}
json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=1)
for fn in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
    sh(f"cp {UPG}/{fn} {OUT}/")
t = time.time()
sd = {k.replace(P, "model."): f.get_tensor(k) for k in f.keys() if k.startswith(P) and "embed_tokens_per_layer" not in k}
save_file(sd, f"{OUT}/model.safetensors"); del sd
print("wrote text ckpt s:", round(time.time() - t), flush=True)

from transformers import AutoTokenizer, Gemma4ForCausalLM
tok = AutoTokenizer.from_pretrained(OUT)
t = time.time()
model = Gemma4ForCausalLM.from_pretrained(OUT, dtype=torch.float32, device_map={"": 0}, attn_implementation="sdpa")
print("load s:", round(time.time() - t), "| mem GB:", round(torch.cuda.memory_allocated(0) / 1e9, 2), flush=True)

class Int4PLE(nn.Module):
    def __init__(self, packed, scales, order, mode, mult):
        super().__init__()
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.order, self.mode, self.mult = order, mode, mult
    def forward(self, ids):
        shp = ids.shape
        p = self.packed[ids.reshape(-1)].to(torch.int16)
        q = center(unpack(p, self.order), self.mode).reshape(-1, 42, 256)
        out = q * self.scales[ids.reshape(-1)].float()[:, :, None] * self.mult
        return out.reshape(*shp, 42 * 256).to(torch.float32)

dev = torch.device("cuda:0")
PK = f.get_tensor(P + "embed_tokens_per_layer.packed").to(dev)
SC = f.get_tensor(P + "embed_tokens_per_layer.scales").to(dev)
mult = best[3] * 16.0   # ScaledEmbedding multiplies upstream weight by sqrt(256)=16
model.model.embed_tokens_per_layer = Int4PLE(PK, SC, best[1], best[2], mult)
print("PLE mult used:", mult, "| mem GB:", round(torch.cuda.memory_allocated(0) / 1e9, 2), flush=True)
import bitsandbytes as bnb
n4 = 0
for m in model.modules():
    if isinstance(m, bnb.nn.Linear4bit):
        n4 += 1; m.compute_dtype = torch.float32
        try: m.weight.quant_state.dtype = torch.float32
        except Exception as ex: print("qs dtype", ex)
print("Linear4bit modules:", n4, flush=True)

# ---------------- 3. LoRA via hooks ----------------
LP = "response.base_model.model.layers."
lora = {}
for k in f.keys():
    if k.startswith(LP) and k.endswith("lora_A.weight"):
        mod = k[len("response.base_model.model."):-len(".lora_A.weight")]
        lora[mod] = (f.get_tensor(k).to(dev).float(), f.get_tensor(k.replace("lora_A", "lora_B")).to(dev).float())
print("LoRA modules:", len(lora), flush=True)
LORA_SCALE = [0.0]
hooks = []
for name, (A, B) in lora.items():
    m = model.model.get_submodule(name)
    def hook(mod, inp, out, A=A, B=B):
        s = LORA_SCALE[0]
        if s == 0: return out
        return out + s * ((inp[0].to(A.dtype) @ A.T) @ B.T).to(out.dtype)
    hooks.append(m.register_forward_hook(hook))
print("hooks:", len(hooks), flush=True)

def ppl(text):
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        return math.exp(model(ids, labels=ids).loss.item())
def chat(msgs, max_new=120):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    new = out[0, ids["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new) / (time.time() - t)

TEXTS = {
 "en": "The clinic is open from nine in the morning to six in the evening. You can book an appointment by calling the front desk or visiting in person.",
 "hi": "क्लिनिक सुबह नौ बजे से शाम छह बजे तक खुला रहता है। आप फ्रंट डेस्क पर फोन करके या खुद आकर अपॉइंटमेंट बुक कर सकते हैं।",
 "ta": "மருத்துவமனை காலை ஒன்பது மணி முதல் மாலை ஆறு மணி வரை திறந்திருக்கும். நீங்கள் முன் மேசையை அழைத்து சந்திப்பை பதிவு செய்யலாம்.",
 "dlg_hi": "<|turn>user\nमुझे कल डॉक्टर से मिलना है।<turn|>\n<|turn>model\nज़रूर, कल आप किस समय आना चाहेंगे? सुबह या शाम?<turn|>\n",
}
PROMPTS = [
 [{"role": "user", "content": "मुझे कल सुबह डॉक्टर का अपॉइंटमेंट चाहिए।"}],
 [{"role": "user", "content": "Hi, I want to check the status of my order."}],
 [{"role": "user", "content": "நாளை மருத்துவரை பார்க்க நேரம் கிடைக்குமா?"}],
]
RESULTS["lora"] = {}
for s in [0.0, 0.5, 1.0, 2.0, 4.0]:
    LORA_SCALE[0] = s
    r = {k: round(ppl(v), 3) for k, v in TEXTS.items()}
    print(f"\n=== LoRA scale {s}: ppl {r}", flush=True)
    outs = []
    for p in PROMPTS:
        txt, tps = chat(p)
        outs.append(txt); print(f"[{tps:.1f} tok/s] {p[0]['content']}\n -> {txt!r}", flush=True)
    RESULTS["lora"][str(s)] = {"ppl": r, "replies": outs}

print("max mem GB:", round(torch.cuda.max_memory_allocated(0) / 1e9, 2))
json.dump(RESULTS, open("/kaggle/working/gemma_probe.json", "w"), ensure_ascii=False, indent=1)
print("DONE")
