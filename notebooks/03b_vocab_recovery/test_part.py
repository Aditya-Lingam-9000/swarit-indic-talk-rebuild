
D1 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"

# ================= k03b: vocab recovery (ASR + TTS), ASR eval with recovered vocab, TTS fp32 + language-id map ================
import glob, os, subprocess, sys, time, traceback
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print("$", c, "\n", (r.stdout + r.stderr)[-1500:], flush=True)
print("installing speech packages (1-2 min)...", flush=True)
sh("pip install -q --no-deps qwen-asr qwen-tts 2>&1 | tail -1; pip install -q transformers==4.57.6 accelerate==1.12.0 nagisa soynlp einops onnxruntime sox qwen-omni-utils 2>&1 | tail -1")
import soundfile as sf, librosa, fsspec, pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import save_file
SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UP = os.path.dirname(glob.glob("/kaggle/input/**/upstream/asr/config.json", recursive=True)[0]).rsplit("/", 1)[0]
f = safe_open(SW, "pt", device="cpu")
WORK = "/kaggle/working"; os.makedirs(f"{WORK}/samples", exist_ok=True)
R = {}
def save(): json.dump(R, open(f"{WORK}/vocab_probe.json", "w"), ensure_ascii=False, indent=1)
LANGS = {"as": "as_in", "bn": "bn_in", "en": "en_us", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in", "ml": "ml_in",
         "mr": "mr_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in", "te": "te_in"}
INDIC = [v for k, v in LANGS.items() if k != "en"]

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
    h, r = norm(h).replace(" ", ""), norm(r).replace(" ", ""); return ed(h, r) / max(1, len(r))
def wer(h, r):
    h, r = norm(h).split(), norm(r).split(); return ed(h, r) / max(1, len(r))

def fleurs_audio(cfg, n):
    url = fleurs_urls(cfg, "test")[0]
    with fsspec.open(url, "rb") as fh:
        t = pq.ParquetFile(fh).read_row_group(0, columns=["transcription", "audio"]).to_pylist()[:n]
    for r in t:
        w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if w.ndim > 1: w = w.mean(1)
        r["wav"] = librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w
    return t
TEST = {}
for k, v in LANGS.items():
    t_ = time.time(); TEST[k] = fleurs_audio(v, 10); print(f"FLEURS test audio {k}: {len(TEST[k])} clips in {time.time() - t_:.0f}s", flush=True)

# ---- candidates ----
t0 = time.time()
print("reading FLEURS transcripts for 11 languages (text only, ~2-5 min)...", flush=True)
texts = fleurs_texts(INDIC)
gv = json.load(open(f"{UP}/gemma/tokenizer.json"))["model"]["vocab"]
gv = gv.keys() if isinstance(gv, dict) else [x[0] for x in gv]
gem = [t.replace("▁", " ") for t in gv if INDIC_RE.search(t)]
cands, nwords = build_candidates(texts, gem)
print(f"texts {len(texts)} words {nwords} gemma-indic {len(gem)} candidates {len(cands)} s {time.time() - t0:.0f}", flush=True)
R["candidates"] = {"texts": len(texts), "words": nwords, "gemma_indic": len(gem), "candidates": len(cands)}

# ---- ASR ----
ASR = "/tmp/asr"; os.makedirs(ASR, exist_ok=True)
sh(f"cp {UP}/asr/*.json {UP}/asr/merges.txt {ASR}/ && rm -f {ASR}/model.safetensors.index.json")
c = json.load(open(f"{ASR}/config.json")); c["thinker_config"]["text_config"]["vocab_size"] = 185660
json.dump(c, open(f"{ASR}/config.json", "w"), indent=1)
save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("asr.")}, f"{ASR}/model.safetensors", metadata={"format": "pt"})
from qwen_asr import Qwen3ASRModel
from qwen_asr.core.transformers_backend import modeling_qwen3_asr as M
_o = M.Qwen3ASRAudioAttention.forward
def _f(self, hidden_states, cu_seqlens=None, attention_mask=None, **kw):
    if attention_mask is None and cu_seqlens is not None and self.config._attn_implementation != "flash_attention_2":
        S = hidden_states.shape[0]
        seg = torch.repeat_interleave(torch.arange(len(cu_seqlens) - 1, device=hidden_states.device), (cu_seqlens[1:] - cu_seqlens[:-1]).long())
        attention_mask = torch.zeros(1, 1, S, S, dtype=hidden_states.dtype, device=hidden_states.device).masked_fill(seg[:, None] != seg[None, :], torch.finfo(hidden_states.dtype).min)
    return _o(self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kw)
M.Qwen3ASRAudioAttention.forward = _f
asr = Qwen3ASRModel.from_pretrained(ASR, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa")
am, proc = asr.model, asr.processor
NB_ASR = len(proc.tokenizer)
t0 = time.time()
amap = recover(am.thinker.model.embed_tokens.weight.detach(), proc.tokenizer, cands, NB_ASR, log=lambda s: print(s, flush=True))
cs = np.array([v[1] for v in amap.values()]); ms = np.array([v[2] for v in amap.values()])
print(f"ASR recovery s {time.time() - t0:.0f} | cos q10/50/90 {np.quantile(cs, [.1, .5, .9]).round(4)} | margin median {np.median(ms):.4f} | frac cos>.95 {np.mean(cs > .95):.3f}", flush=True)
save_map(amap, f"{WORK}/asr_vocab_map.json")
R["asr_recovery"] = {"cos_q": np.quantile(cs, [.1, .25, .5, .75, .9]).round(4).tolist(), "margin_median": float(np.median(ms))}
dec = ExtDecoder(proc.tokenizer, amap, NB_ASR)

def prompt():
    try: return asr._build_text_prompt(context="", force_language=None)
    except Exception:
        return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
def transcribe(wav, max_new=200):
    inputs = proc(text=[prompt()], audio=[wav], return_tensors="pt", padding=True)
    inputs = {k: (v.to("cuda:0").half() if v.is_floating_point() else v.to("cuda:0")) for k, v in inputs.items()}
    with torch.no_grad():
        out = am.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=151643, repetition_penalty=1.05)
    seq = getattr(out, "sequences", out)[0, inputs["input_ids"].shape[1]:].tolist()
    raw = dec.decode(seq, skip_special_tokens=False)
    txt = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    lang = None
    if "<asr_text>" in txt:
        head, txt = txt.split("<asr_text>", 1); lang = head.replace("language", "").strip()
    return txt.strip(), lang

R["asr_eval"] = {}
for code, rows in TEST.items():
    cers, wers, langs = [], [], []
    for i, r in enumerate(rows):
        h, lg = transcribe(r["wav"]); cers.append(cer(h, r["transcription"])); wers.append(wer(h, r["transcription"])); langs.append(lg)
        if i < 2: print(f"[{code}] REF: {r['transcription']}\n     HYP({lg}): {h}", flush=True)
    R["asr_eval"][code] = {"cer": round(float(np.mean(cers)), 4), "wer": round(float(np.mean(wers)), 4), "lang_tags": langs}
    print(code, R["asr_eval"][code], flush=True); save()

# ---- TTS (fp32) ----
try:
    TTS = "/tmp/tts"; os.makedirs(f"{TTS}/speech_tokenizer", exist_ok=True)
    sh(f"cp {UP}/tts/*.json {UP}/tts/merges.txt {TTS}/; cp {UP}/tts/speech_tokenizer/*.json {TTS}/speech_tokenizer/")
    main = {k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.talker.")}
    TEXT_E = main.pop("talker.model.text_embedding.weight"); CODEC_E = main.pop("talker.model.codec_embedding.weight")
    save_file(main, f"{TTS}/model.safetensors", metadata={"format": "pt"}); del main
    save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.encoder.") or k.startswith("tts.decoder.")},
              f"{TTS}/speech_tokenizer/model.safetensors", metadata={"format": "pt"})
    VOICES = {v: f.get_tensor(f"tts.voice_{v}.embedding").float() for v in ["female", "male"]}
    from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem
    tts = Qwen3TTSModel.from_pretrained(TTS, device_map=D1, dtype=torch.float32, attn_implementation="sdpa")
    tk = tts.model.talker
    tk.model.text_embedding = nn.Embedding.from_pretrained(TEXT_E.to(D1, torch.float32), freeze=True)
    tk.model.codec_embedding = nn.Embedding.from_pretrained(CODEC_E.to(D1, torch.float32), freeze=True)
    cl = tts.model.config.talker_config.codec_language_id
    for i in range(3072, 3083):
        cl[f"id{i}"] = i
        if f"id{i}" not in tts.model.supported_languages: tts.model.supported_languages.append(f"id{i}")
    ttok = tts.processor.tokenizer if hasattr(tts.processor, "tokenizer") else tts.processor
    NB_TTS = len(ttok)
    t0 = time.time()
    tmap = recover(TEXT_E.to(D1), ttok, cands, NB_TTS, log=lambda s: print(s, flush=True))
    cs = np.array([v[1] for v in tmap.values()])
    print(f"TTS recovery s {time.time() - t0:.0f} | cos q10/50/90 {np.quantile(cs, [.1, .5, .9]).round(4)}", flush=True)
    save_map(tmap, f"{WORK}/tts_vocab_map.json"); R["tts_recovery"] = {"cos_q": np.quantile(cs, [.1, .25, .5, .75, .9]).round(4).tolist()}
    # overlap of recovered strings between ASR and TTS
    sa = {v[0] for v in amap.values()}; st = {v[0] for v in tmap.values()}
    R["asr_tts_string_overlap"] = len(sa & st); print("ASR/TTS recovered string overlap", len(sa & st), "of", len(st), flush=True)
    enc = ExtEncoder(ttok, tmap)
    base_ids = tts._tokenize_texts([tts._build_assistant_text("")])[0][0].tolist()
    PRE, SUF = base_ids[:3], base_ids[3:]
    print("TTS wrapper ids", PRE, SUF, flush=True)
    MODE = ["base"]
    _orig_tok = tts._tokenize_texts
    def _tok(texts):
        if MODE[0] == "base": return _orig_tok(texts)
        out = []
        for t in texts:
            m_ = re.match(r"<\|im_start\|>assistant\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n$", t, re.S)
            if not m_: out.append(_orig_tok([t])[0]); continue
            ids = PRE + enc.encode(m_.group(1)) + SUF
            out.append(torch.tensor([ids], device=tts.device))
        return out
    tts._tokenize_texts = _tok
    def speak(text, lang, voice="female", seed=0):
        torch.manual_seed(seed)
        item = VoiceClonePromptItem(ref_code=None, ref_spk_embedding=VOICES[voice], x_vector_only_mode=True, icl_mode=False, ref_text=None)
        wavs, sr = tts.generate_voice_clone(text=text, language=lang, voice_clone_prompt=[item], non_streaming_mode=True, max_new_tokens=300)
        return np.asarray(wavs[0], dtype=np.float32), sr
    def rt(text, lang, voice="female"):
        t = time.time(); w, sr = speak(text, lang, voice); dt = time.time() - t
        h, lg = transcribe(librosa.resample(w, orig_sr=sr, target_sr=16000))
        return cer(h, text), h, lg, w, sr, dt / max(0.1, len(w) / sr)
    c_, h, lg, w, sr, rtf = rt("Hello, your appointment is booked for tomorrow at ten in the morning.", "english")
    print(f"EN fp32 round trip cer {c_:.3f} rtf {rtf:.2f}: {h}", flush=True); sf.write(f"{WORK}/samples/en_english_female.wav", w, sr)
    R["tts_en"] = {"cer": c_, "hyp": h, "rtf": rtf}; save()
    sent = {}
    for code in LANGS:
        if code == "en": continue
        rs = sorted(TEST[code], key=lambda r: len(r["transcription"]))
        sent[code] = rs[1]["transcription"]
    R["tts_enc_compare"] = {}
    for code, text in sent.items():
        res = {}
        for mode in ["base", "ext"]:
            MODE[0] = mode
            c_, h, lg, w, sr, rtf = rt(text, "auto")
            res[mode] = {"cer": round(c_, 3), "hyp": h, "lang": lg, "rtf": round(rtf, 2)}
        R["tts_enc_compare"][code] = res; print(code, "TEXT:", text, "\n   ", res, flush=True); save()
    better = "ext" if np.mean([v["ext"]["cer"] for v in R["tts_enc_compare"].values()]) <= np.mean([v["base"]["cer"] for v in R["tts_enc_compare"].values()]) else "base"
    MODE[0] = better; print("using encoding", better, flush=True); R["tts_encoding"] = better
    Mx = {}
    for code, text in sent.items():
        Mx[code] = {}
        for lid in ["auto"] + [f"id{i}" for i in range(3072, 3083)]:
            try:
                c_, h, lg, w, sr, rtf = rt(text, lid); Mx[code][lid] = round(c_, 3)
            except Exception as ex:
                Mx[code][lid] = None; print("fail", code, lid, ex)
        b = min((v, k) for k, v in Mx[code].items() if v is not None)
        print(f"{code}: best {b} | {Mx[code]}", flush=True); R["tts_lang_matrix"] = Mx; save()
    R["tts_best"] = {}
    for code, text in sent.items():
        lid = min((v, k) for k, v in Mx[code].items() if v is not None)[1]
        for voice in ["female", "male"]:
            c_, h, lg, w, sr, rtf = rt(text, lid, voice)
            sf.write(f"{WORK}/samples/{code}_{lid}_{voice}.wav", w, sr)
            R["tts_best"][f"{code}_{voice}"] = {"id": lid, "cer": round(c_, 3), "rtf": round(rtf, 2), "hyp": h}
        save()
except Exception:
    traceback.print_exc()
save(); print("max mem", [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]); print("DONE")
