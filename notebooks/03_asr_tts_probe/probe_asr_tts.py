# Swarit Indic Talk - step 03: ASR + TTS probe.
#  A) build loadable dirs for ASR (Qwen3-ASR 1.7B, vocab 185660) and TTS (Qwen3-TTS 0.6B, text vocab 185374, codec 3083)
#  B) ASR on FLEURS test clips for 12 languages: CER/WER with new-token ids masked; how often unmasked decoding wants new ids
#  C) TTS: map the 11 new codec language ids (3072..3082) by synthesizing each language with each id and transcribing
#  D) vocab-recovery feasibility: are new-token embeddings ~ mean of base sub-token embeddings of real Indic strings?
import glob, io, json, os, re, subprocess, sys, time, traceback, unicodedata

def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print("$", c, "\n", (r.stdout + r.stderr)[-2000:], flush=True)

sh("pip install -q --no-deps qwen-asr qwen-tts 2>&1 | tail -2; "
   "pip install -q transformers==4.57.6 accelerate==1.12.0 nagisa soynlp einops onnxruntime sox qwen-omni-utils 2>&1 | tail -3; "
   "pip list 2>/dev/null | grep -iE '^(torch|torchaudio|transformers|accelerate|qwen-asr|qwen-tts|librosa) '; nvidia-smi --query-gpu=name,memory.total --format=csv")

import numpy as np, torch, torch.nn as nn, soundfile as sf, librosa, fsspec, pyarrow.parquet as pq, urllib.request
from safetensors import safe_open
from safetensors.torch import save_file

SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UP = os.path.dirname(glob.glob("/kaggle/input/**/upstream/asr/config.json", recursive=True)[0]).rsplit("/", 1)[0]
f = safe_open(SW, "pt", device="cpu")
WORK = "/kaggle/working"; os.makedirs(f"{WORK}/samples", exist_ok=True)
R = {}
def save():
    json.dump(R, open(f"{WORK}/asr_tts_probe.json", "w"), ensure_ascii=False, indent=1)

# ---------------- data: FLEURS ----------------
LANGS = {"as": "as_in", "bn": "bn_in", "en": "en_us", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in", "ml": "ml_in",
         "mr": "mr_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in", "te": "te_in"}
NAMES = {"as": "Assamese", "bn": "Bengali", "en": "English", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada",
         "ml": "Malayalam", "mr": "Marathi", "or": "Odia", "pa": "Punjabi", "ta": "Tamil", "te": "Telugu"}
def fleurs_urls(cfg, split):
    return json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg}/{split}"))
def fleurs_rows(cfg, split, n, with_audio=True):
    url = fleurs_urls(cfg, split)[0]
    cols = ["transcription", "raw_transcription"] + (["audio"] if with_audio else [])
    with fsspec.open(url, "rb") as fh:
        pf = pq.ParquetFile(fh)
        t = pf.read_row_group(0, columns=cols).to_pylist()
    rows = []
    for r in t[:n]:
        if with_audio:
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if wav.ndim > 1: wav = wav.mean(1)
            if sr != 16000: wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            r["wav"] = wav
        rows.append(r)
    return rows

def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(ch if not unicodedata.category(ch).startswith("P") else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()
def ed(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]
def cer(h, r):
    h, r = norm(h).replace(" ", ""), norm(r).replace(" ", "")
    return ed(h, r) / max(1, len(r))
def wer(h, r):
    h, r = norm(h).split(), norm(r).split()
    return ed(h, r) / max(1, len(r))

TEST = {}
t = time.time()
for code, cfg in LANGS.items():
    try:
        TEST[code] = fleurs_rows(cfg, "test", 8)
    except Exception as ex:
        print("fleurs fail", code, ex)
print("fleurs loaded s:", round(time.time() - t), {k: len(v) for k, v in TEST.items()}, flush=True)

# ---------------- A) ASR dir ----------------
ASR = "/tmp/asr"; os.makedirs(ASR, exist_ok=True)
sh(f"cp {UP}/asr/*.json {UP}/asr/merges.txt {ASR}/ && rm -f {ASR}/model.safetensors.index.json")
c = json.load(open(f"{ASR}/config.json")); c["thinker_config"]["text_config"]["vocab_size"] = 185660
json.dump(c, open(f"{ASR}/config.json", "w"), indent=1)
save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("asr.")}, f"{ASR}/model.safetensors", metadata={"format": "pt"})

import qwen_asr
from qwen_asr import Qwen3ASRModel
from transformers import LogitsProcessor, LogitsProcessorList
# windowed audio attention for non-FA2 backends (see research notes)
try:
    from qwen_asr.core.transformers_backend import modeling_qwen3_asr as M
    _o = M.Qwen3ASRAudioAttention.forward
    def _f(self, hidden_states, cu_seqlens=None, attention_mask=None, **kw):
        if attention_mask is None and cu_seqlens is not None and self.config._attn_implementation != "flash_attention_2":
            S = hidden_states.shape[0]
            seg = torch.repeat_interleave(torch.arange(len(cu_seqlens) - 1, device=hidden_states.device),
                                          (cu_seqlens[1:] - cu_seqlens[:-1]).long())
            attention_mask = torch.zeros(1, 1, S, S, dtype=hidden_states.dtype, device=hidden_states.device).masked_fill(
                seg[:, None] != seg[None, :], torch.finfo(hidden_states.dtype).min)
        return _o(self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kw)
    M.Qwen3ASRAudioAttention.forward = _f
    print("audio window patch applied", flush=True)
except Exception as ex:
    print("window patch failed:", ex)

t = time.time()
asr = Qwen3ASRModel.from_pretrained(ASR, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa")
am, proc = asr.model, asr.processor
th = am.thinker
print("ASR load s:", round(time.time() - t), "| tied:", th.lm_head.weight.data_ptr() == th.model.embed_tokens.weight.data_ptr(),
      "| embed", tuple(th.model.embed_tokens.weight.shape), "| len(tok)", len(proc.tokenizer), flush=True)
if th.lm_head.weight.data_ptr() != th.model.embed_tokens.weight.data_ptr():
    th.lm_head.weight = th.model.embed_tokens.weight; print("re-tied lm_head")
NTOK = len(proc.tokenizer)

class MaskAbove(LogitsProcessor):
    def __init__(s, n): s.n = n
    def __call__(s, input_ids, scores):
        scores[:, s.n:] = float("-inf"); return scores

def prompt_for(lang_name=None):
    try:
        return asr._build_text_prompt(context="", force_language=lang_name)
    except Exception:
        p = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
             "<|im_start|>assistant\n")
        return p + (f"language {lang_name}<asr_text>" if lang_name else "")

def transcribe(wav, lang_name=None, mask=True, max_new=256):
    inputs = proc(text=[prompt_for(lang_name)], audio=[wav], return_tensors="pt", padding=True)
    inputs = {k: (v.to("cuda:0").half() if v.is_floating_point() else v.to("cuda:0")) for k, v in inputs.items()}
    kw = dict(max_new_tokens=max_new, do_sample=False, pad_token_id=151643)
    if mask: kw["logits_processor"] = LogitsProcessorList([MaskAbove(NTOK)])
    with torch.no_grad():
        out = am.generate(**inputs, **kw)
    seq = getattr(out, "sequences", out)[0, inputs["input_ids"].shape[1]:].tolist()
    n_new = sum(1 for i in seq if i >= NTOK)
    txt = proc.tokenizer.decode([i for i in seq if i < NTOK], skip_special_tokens=True)
    if "<asr_text>" in txt: txt = txt.split("<asr_text>", 1)[1]
    elif lang_name is None and txt.startswith("language "): txt = txt.split("\n", 1)[-1]
    return txt.strip(), n_new, len(seq)

R["asr"] = {}
try:
    for code, rows in TEST.items():
        res = {"cer_mask_auto": [], "wer_mask_auto": [], "cer_mask_forced": [], "newtok_frac_unmasked": [], "cer_unmasked_dropnew": [], "rtf": []}
        for i, r in enumerate(rows):
            ref = r["transcription"]
            t = time.time(); h, _, _ = transcribe(r["wav"], None, True); dt = time.time() - t
            res["rtf"].append(dt / (len(r["wav"]) / 16000))
            res["cer_mask_auto"].append(cer(h, ref)); res["wer_mask_auto"].append(wer(h, ref))
            hf, _, _ = transcribe(r["wav"], NAMES[code], True); res["cer_mask_forced"].append(cer(hf, ref))
            hu, n_new, n_all = transcribe(r["wav"], None, False); res["newtok_frac_unmasked"].append(n_new / max(1, n_all))
            res["cer_unmasked_dropnew"].append(cer(hu, ref))
            if i < 2:
                print(f"[{code}] REF: {ref}\n      AUTO: {h}\n      FORCED: {hf}\n      UNMASKED(new ids dropped, {n_new}/{n_all} new): {hu}", flush=True)
        R["asr"][code] = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
        print(code, R["asr"][code], flush=True); save()
except Exception:
    traceback.print_exc()

# ---------------- D) vocab-recovery feasibility (ASR embeddings) ----------------
try:
    E = th.model.embed_tokens.weight.detach().float()
    old, new = E[:151643], E[151936:]
    print("old row norm mean/std", old.norm(dim=1).mean().item(), old.norm(dim=1).std().item(),
          "| new row norm mean/std", new.norm(dim=1).mean().item(), new.norm(dim=1).std().item(),
          "| unused 151705..151935 norm", E[151705:151936].norm(dim=1).mean().item(), flush=True)
    on = nn.functional.normalize(old, dim=1); nn_ = nn.functional.normalize(new, dim=1)
    best_old = torch.cat([(nn_[i:i + 4096] @ on.T).max(1).values for i in range(0, len(nn_), 4096)])
    print("new->nearest old cos quantiles", torch.quantile(best_old, torch.tensor([.1, .5, .9], device=best_old.device)).tolist(), flush=True)
    # candidate strings from FLEURS train transcripts (text column only)
    words = {}
    for code, cfg in LANGS.items():
        if code == "en": continue
        try:
            for r in fleurs_rows(cfg, "train", 100000, with_audio=False):
                for w in norm(r["transcription"]).split():
                    words[w] = words.get(w, 0) + 1
        except Exception as ex:
            print("train text fail", code, ex)
    cands = set()
    for w in words:
        cands.add(" " + w); cands.add(w)
        L = len(w)
        for a in range(L):
            for b in range(a + 2, min(L, a + 9) + 1):
                cands.add(w[a:b])
                if a == 0: cands.add(" " + w[a:b])
    cands = list(cands)
    tok = proc.tokenizer
    enc = tok(cands, add_special_tokens=False).input_ids
    keep = [(c, ids) for c, ids in zip(cands, enc) if 2 <= len(ids) <= 24]
    print("words", len(words), "| candidates multi-token", len(keep), flush=True)
    bag = nn.EmbeddingBag.from_pretrained(E[:NTOK], mode="mean", freeze=True)
    best_cos = torch.full((len(new),), -1.0, device=E.device); best_idx = torch.zeros(len(new), dtype=torch.long, device=E.device)
    B = 8192
    for s in range(0, len(keep), B):
        chunk = keep[s:s + B]
        flat = torch.tensor([i for _, ids in chunk for i in ids], device=E.device)
        offs = torch.tensor([0] + list(np.cumsum([len(ids) for _, ids in chunk])[:-1]), device=E.device)
        cv = nn.functional.normalize(bag(flat, offs), dim=1)
        sim = nn_ @ cv.T
        v, ix = sim.max(1)
        upd = v > best_cos
        best_cos[upd] = v[upd]; best_idx[upd] = ix[upd] + s
    qs = torch.quantile(best_cos, torch.tensor([.1, .25, .5, .75, .9], device=E.device)).tolist()
    frac = {th_: round((best_cos > th_).float().mean().item(), 4) for th_ in [0.8, 0.9, 0.95, 0.98, 0.99]}
    print("new-row best candidate cos quantiles", qs, "| frac above", frac, flush=True)
    top = torch.argsort(best_cos, descending=True)
    ex = [(151936 + int(i), keep[int(best_idx[i])][0], round(best_cos[i].item(), 4)) for i in top[:40]]
    mid = [(151936 + int(i), keep[int(best_idx[i])][0], round(best_cos[i].item(), 4)) for i in top[len(top) // 2: len(top) // 2 + 15]]
    print("top matches", ex, "\nmedian-ish matches", mid, flush=True)
    R["vocab_recovery"] = {"cos_quantiles": qs, "frac_above": frac, "top": ex, "mid": mid,
                           "nearest_old_cos_median": torch.median(best_old).item()}
    save()
except Exception:
    traceback.print_exc()

# free ASR GPU? keep on cuda:0, put TTS on cuda:1
# ---------------- C) TTS ----------------
try:
    TTS = "/tmp/tts"; os.makedirs(f"{TTS}/speech_tokenizer", exist_ok=True)
    sh(f"cp {UP}/tts/*.json {UP}/tts/merges.txt {TTS}/; cp {UP}/tts/speech_tokenizer/*.json {TTS}/speech_tokenizer/")
    main = {k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.talker.")}
    TEXT_E = main.pop("talker.model.text_embedding.weight"); CODEC_E = main.pop("talker.model.codec_embedding.weight")
    save_file(main, f"{TTS}/model.safetensors", metadata={"format": "pt"})
    save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.encoder.") or k.startswith("tts.decoder.")},
              f"{TTS}/speech_tokenizer/model.safetensors", metadata={"format": "pt"})
    VOICES = {v: f.get_tensor(f"tts.voice_{v}.embedding").float() for v in ["female", "male"]}
    print("voice norms", {k: round(v.norm().item(), 3) for k, v in VOICES.items()}, flush=True)
    del main
    from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem
    def load_tts(dtype):
        m = Qwen3TTSModel.from_pretrained(TTS, device_map="cuda:1", dtype=dtype, attn_implementation="sdpa")
        tk = m.model.talker
        tk.model.text_embedding = nn.Embedding.from_pretrained(TEXT_E.to("cuda:1", dtype), freeze=True)
        tk.model.codec_embedding = nn.Embedding.from_pretrained(CODEC_E.to("cuda:1", dtype), freeze=True)
        m.model.speech_tokenizer.model.float()
        cl = m.model.config.talker_config.codec_language_id
        for i in range(3072, 3083):
            cl[f"id{i}"] = i
            if f"id{i}" not in m.model.supported_languages: m.model.supported_languages.append(f"id{i}")
        return m
    t = time.time()
    tts = load_tts(torch.float16)
    print("TTS load s:", round(time.time() - t), "| mem GB cuda1:", round(torch.cuda.memory_allocated(1) / 1e9, 2), flush=True)
    def speak(m, text, lang, voice="female", seed=0, **kw):
        torch.manual_seed(seed)
        item = VoiceClonePromptItem(ref_code=None, ref_spk_embedding=VOICES[voice], x_vector_only_mode=True, icl_mode=False, ref_text=None)
        wavs, sr = m.generate_voice_clone(text=text, language=lang, voice_clone_prompt=[item], non_streaming_mode=True,
                                          max_new_tokens=400, **kw)
        return np.asarray(wavs[0], dtype=np.float32), sr
    # sanity: English with English id, fp16 check
    w, sr = speak(tts, "Hello, your appointment is booked for tomorrow at ten in the morning.", "english")
    bad = (not np.isfinite(w).all()) or np.abs(w).max() < 1e-3
    print("fp16 english sample len s:", len(w) / sr, "| max", float(np.abs(w).max()), "| bad:", bad, flush=True)
    if bad:
        del tts; torch.cuda.empty_cache(); tts = load_tts(torch.float32); print("fell back to fp32 TTS")
        w, sr = speak(tts, "Hello, your appointment is booked for tomorrow at ten in the morning.", "english")
    sf.write(f"{WORK}/samples/en_english_female.wav", w, sr)
    h, _, _ = transcribe(librosa.resample(w, orig_sr=sr, target_sr=16000))
    print("EN round trip:", h, flush=True)
    R["tts_english_roundtrip"] = h

    # language-id mapping matrix
    sent = {}
    for code in LANGS:
        if code == "en": continue
        rs = sorted(TEST.get(code, []), key=lambda r: len(r["transcription"]))
        if rs: sent[code] = rs[0]["transcription"]
    ids_try = ["auto"] + [f"id{i}" for i in range(3072, 3083)]
    M_ = {}
    t = time.time()
    for code, text in sent.items():
        M_[code] = {}
        for lid in ids_try:
            try:
                w, sr = speak(tts, text, lid)
                h, _, _ = transcribe(librosa.resample(w, orig_sr=sr, target_sr=16000))
                M_[code][lid] = round(cer(h, text), 3)
            except Exception as ex:
                M_[code][lid] = None; print("gen fail", code, lid, ex)
        best = min((v, k) for k, v in M_[code].items() if v is not None)
        print(f"{code}: best {best} | {M_[code]}", flush=True)
        R["tts_lang_matrix"] = M_; save()
    print("matrix s:", round(time.time() - t), flush=True)
    # save one sample per language with its best id, both voices
    R["tts_best_id"] = {}
    for code, text in sent.items():
        lid = min((v, k) for k, v in M_[code].items() if v is not None)[1]
        R["tts_best_id"][code] = lid
        for voice in ["female", "male"]:
            t = time.time(); w, sr = speak(tts, text, lid, voice=voice); dt = time.time() - t
            sf.write(f"{WORK}/samples/{code}_{lid}_{voice}.wav", w, sr)
            if voice == "female": R.setdefault("tts_rtf", {})[code] = round(dt / (len(w) / sr), 3)
    save()
except Exception:
    traceback.print_exc()
save()
print("max mem GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())])
print("DONE")
