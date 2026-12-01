# Swarit Indic Talk - step 04: conversation detector probe (wav2vec2 XLS-R 300M + vad/turn/language/policy heads).
#  1) work out the custom 4-bit group quantization (packed U8 + per-group scale + scalar zero) vs upstream weights
#  2) load into transformers Wav2Vec2Model
#  3) discover head semantics: language label order (FLEURS), VAD speech class (silence vs speech), turn class (complete vs cut)
import glob, io, itertools, json, os, subprocess, time, traceback, urllib.request
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf, librosa, fsspec, pyarrow.parquet as pq
from safetensors import safe_open

SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UPW = os.path.dirname(glob.glob("/kaggle/input/**/upstream/w2v/config.json", recursive=True)[0])
f = safe_open(SW, "pt", device="cpu")
PFX = "detector.state_dict."
R = {}
def save(): json.dump(R, open("/kaggle/working/detector_probe.json", "w"), indent=1, ensure_ascii=False)

from huggingface_hub import hf_hub_download
upb = torch.load(hf_hub_download("facebook/wav2vec2-xls-r-300m", "pytorch_model.bin"), map_location="cpu", weights_only=True)
upb = {k.replace("wav2vec2.", ""): v for k, v in upb.items()}
print("upstream keys sample", list(upb)[:5], flush=True)
zeros = {k[len(PFX):-5]: f.get_tensor(k).item() for k in f.keys() if k.startswith(PFX) and k.endswith(".zero")}
print("distinct zero values:", sorted(set(zeros.values())), flush=True)

def unpack(p, order):
    p = p.to(torch.int16); lo, hi = p & 15, (p >> 4) & 15
    return (torch.stack([lo, hi], -1) if order == "lohi" else torch.stack([hi, lo], -1)).reshape(-1)
SIGNED = [True]
def deq(name, order, layout="row"):
    p = f.get_tensor(PFX + name + ".packed"); s = f.get_tensor(PFX + name + ".scale").float(); z = zeros[name]
    out, g = s.shape
    q = unpack(p, order)
    if SIGNED[0] is True: q = torch.where(q >= 8, q - 16, q)
    elif SIGNED[0] == "off8": q = q - 8
    q = q.float() - z
    inn = q.numel() // out; gs = inn // g
    if layout == "row":
        W = q.reshape(out, g, gs) * s[:, :, None]
        return W.reshape(out, inn)
    W = q.reshape(inn, out).T.reshape(out, g, gs) * s[:, :, None]   # column-major storage variant
    return W.reshape(out, inn)

# 1) calibration on a few layers
best = None
for signed, order, layout in itertools.product(["off8", True, False], ["lohi", "hilo"], ["row", "col"]):
    SIGNED[0] = signed
    cs = []
    for name in ["encoder.encoder.layers.0.attention.q_proj", "encoder.encoder.layers.11.feed_forward.intermediate_dense",
                 "encoder.encoder.layers.23.feed_forward.output_dense", "encoder.feature_projection.projection"]:
        W = deq(name, order, layout); U = upb[name[len("encoder."):] + ".weight"].float()
        cs.append(torch.corrcoef(torch.stack([W.flatten(), U.flatten()]))[0, 1].item())
    print(f"detector variant signed={signed} {order} {layout}: corr {np.round(cs, 4).tolist()}", flush=True)
    if best is None or np.mean(cs) > best[0]: best = (float(np.mean(cs)), order, layout, signed)
SIGNED[0] = best[3]
print("BEST detector dequant:", best, flush=True)
R["dequant"] = {"corr": best[0], "order": best[1], "layout": best[2], "signed": best[3]}

# 2) load encoder
from transformers import Wav2Vec2Config, Wav2Vec2Model
cfg = Wav2Vec2Config.from_pretrained(UPW)
enc = Wav2Vec2Model(cfg)
sd = {}
for k in f.keys():
    if not k.startswith(PFX + "encoder."): continue
    n = k[len(PFX + "encoder."):]
    if n.endswith(".packed"):
        base = n[:-7]; sd[base + ".weight"] = deq("encoder." + base, best[1], best[2])
    elif n.endswith(".scale") or n.endswith(".zero"):
        continue
    else:
        sd[n] = f.get_tensor(k).float()
missing, unexpected = enc.load_state_dict(sd, strict=False)
print("encoder missing:", missing, "\nunexpected:", unexpected, flush=True)
enc = enc.cuda().eval()

def head_params(name, quant):
    P = {}
    base = (PFX + "heads." + name) if quant else ("detector." + name)
    P["gamma"] = f.get_tensor(base + ".gamma").float().cuda()
    P["ll"] = f.get_tensor(base + ".layer_logits").float().cuda()
    for lin in ["project", "output"]:
        if quant:
            P[lin + ".w"] = deq(("heads." + name + "." + lin), best[1], best[2]).cuda()
        else:
            P[lin + ".w"] = f.get_tensor(base + f".{lin}.weight").float().cuda()
        P[lin + ".b"] = f.get_tensor(base + f".{lin}.bias").float().cuda()
    return P
HEADS = {"vad": head_params("vad", True), "turn": head_params("turn", True), "language": head_params("language", True),
         "policy": head_params("policy_head", False)}
print({k: (tuple(v["project.w"].shape), tuple(v["output.w"].shape), round(v["gamma"].item(), 3),
           torch.softmax(v["ll"], 0).topk(3).indices.tolist()) for k, v in HEADS.items()}, flush=True)

ACT = {"gelu": F.gelu, "relu": F.relu, "tanh": torch.tanh, "none": lambda x: x}
def feats(wav):
    x = torch.tensor(wav, dtype=torch.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad():
        o = enc(x[None].cuda(), output_hidden_states=True)
    return torch.stack(o.hidden_states[1:], 0)[:, 0]   # [24, T, 1024]
def head(H, P, act="gelu", pool="mean"):
    w = torch.softmax(P["ll"], 0)
    x = (w[:, None, None] * H).sum(0) * P["gamma"]       # [T, 1024]
    if pool == "mean": x = x.mean(0, keepdim=True)
    if pool == "last": x = x[-25:].mean(0, keepdim=True)
    h = ACT[act](x @ P["project.w"].T + P["project.b"])
    return h @ P["output.w"].T + P["output.b"]           # [T or 1, N]

# data
LANGS = ["as_in", "bn_in", "en_us", "gu_in", "hi_in", "kn_in", "ml_in", "mr_in", "or_in", "pa_in", "ta_in", "te_in"]
def fleurs(cfg, n=10):
    url = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg}/test"))[0]
    with fsspec.open(url, "rb") as fh:
        t = pq.ParquetFile(fh).read_row_group(0, columns=["audio"]).to_pylist()[:n]
    out = []
    for r in t:
        w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if w.ndim > 1: w = w.mean(1)
        out.append(librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w)
    return out
DATA = {c: fleurs(c) for c in LANGS}
print("data", {k: len(v) for k, v in DATA.items()}, flush=True)
HS = {c: [feats(w) for w in ws] for c, ws in DATA.items()}

# 3a) language head: best act/pool by best-permutation accuracy
from scipy.optimize import linear_sum_assignment
R["language"] = {}
for act in ACT:
    for pool in ["mean", "frames_mean"]:
        conf = np.zeros((12, 12))
        for i, c in enumerate(LANGS):
            for H in HS[c]:
                if pool == "mean": lg = head(H, HEADS["language"], act, "mean")[0]
                else: lg = head(H, HEADS["language"], act, "none").mean(0)
                conf[i, lg.argmax().item()] += 1
        r_, c_ = linear_sum_assignment(-conf)
        acc = conf[r_, c_].sum() / conf.sum()
        diag = np.trace(conf) / conf.sum()
        R["language"][f"{act}/{pool}"] = {"perm_acc": round(acc, 3), "identity_acc(alphabetical)": round(diag, 3),
                                         "mapping": {LANGS[a]: int(b) for a, b in zip(r_, c_)}}
        print(f"language {act}/{pool}: best-perm acc {acc:.3f}, alphabetical-order acc {diag:.3f}, map {dict(zip([LANGS[a] for a in r_], c_.tolist()))}", flush=True)
save()

# 3b) VAD: silence/noise vs speech, per-frame
rng = np.random.default_rng(0)
sil = [np.zeros(32000, np.float32) + rng.normal(0, 1e-4, 32000).astype(np.float32),
       rng.normal(0, 0.01, 32000).astype(np.float32)]
R["vad"] = {}
for act in ["gelu", "relu", "tanh", "none"]:
    sp = torch.cat([head(H, HEADS["vad"], act, "none").softmax(-1) for c in LANGS for H in HS[c][:3]]).mean(0).tolist()
    si = torch.cat([head(feats(w), HEADS["vad"], act, "none").softmax(-1) for w in sil]).mean(0).tolist()
    R["vad"][act] = {"speech_mean_probs": sp, "silence_mean_probs": si}
    print(f"VAD {act}: speech {np.round(sp, 3)} silence {np.round(si, 3)}", flush=True)
save()

# 3c) turn: complete utterance (+0.6 s silence) vs cut at 55% (mid-utterance)
R["turn"] = {}
for act in ["gelu", "relu", "tanh", "none"]:
    for pool in ["last", "mean"]:
        comp, cut = [], []
        for c in LANGS:
            for w in DATA[c][:5]:
                wc = np.concatenate([w, np.zeros(9600, np.float32)])
                wcut = w[: int(len(w) * 0.55)]
                comp.append(head(feats(wc), HEADS["turn"], act, pool).softmax(-1)[0].tolist())
                cut.append(head(feats(wcut), HEADS["turn"], act, pool).softmax(-1)[0].tolist())
        R["turn"][f"{act}/{pool}"] = {"complete_mean": np.mean(comp, 0).round(3).tolist(), "cut_mean": np.mean(cut, 0).round(3).tolist()}
        print(f"turn {act}/{pool}: complete {np.mean(comp, 0).round(3)} cut {np.mean(cut, 0).round(3)}", flush=True)
save()

# 3d) policy head (9 classes, labels unknown): just distributions
pol = {}
for name, ws in [("speech_complete", [np.concatenate([w, np.zeros(9600, np.float32)]) for w in DATA["hi_in"][:5]]),
                 ("speech_cut", [w[: int(len(w) * 0.55)] for w in DATA["hi_in"][:5]]), ("silence", sil)]:
    pol[name] = np.mean([head(feats(w), HEADS["policy"], "gelu", "last").softmax(-1)[0].tolist() for w in ws], 0).round(3).tolist()
print("policy distributions", pol, flush=True)
R["policy"] = pol
# timing
w = DATA["hi_in"][0][:16000 * 2]; torch.cuda.synchronize(); t = time.time()
for _ in range(10): feats(w)
torch.cuda.synchronize(); R["ms_per_2s_window"] = round((time.time() - t) * 100, 1)
print("ms per 2 s window", R["ms_per_2s_window"])
save(); print("DONE")
