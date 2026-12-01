
D1 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"

# ================= k03d: vocab v3 (anagram tie-break by corpus frequency) vs v2 ================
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


# ---- candidates with corpus frequency ----
t0 = time.time()
print("reading FLEURS transcripts for 11 languages (text only, ~2-5 min)...", flush=True)
texts = fleurs_texts(INDIC)
gv = json.load(open(f"{UP}/gemma/tokenizer.json"))["model"]["vocab"]
gv = gv.keys() if isinstance(gv, dict) else [x[0] for x in gv]
gem = [t.replace("▁", " ") for t in gv if INDIC_RE.search(t)]
cands, nwords, FREQ = build_candidates_freq(texts, gem)
print(f"candidates {len(cands)} s {time.time() - t0:.0f}", flush=True)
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
cands3 = dedupe_anagrams(cands, proc.tokenizer, FREQ)
print(f"after anagram dedupe: {len(cands3)} of {len(cands)}", flush=True)
R["candidates"] = {"all": len(cands), "deduped": len(cands3)}

# ---- ASR: v2 vs v3 ----
E = am.thinker.model.embed_tokens.weight.detach()
LOG = lambda s: print(s, flush=True)
m2 = recover_v2(E, proc.tokenizer, cands, NB_ASR, batch=8192, log=LOG)
m3 = recover_v2(E, proc.tokenizer, cands3, NB_ASR, batch=8192, log=LOG)
save_map(m3, f"{WORK}/asr_vocab_map_v3.json")
changed = [(i, m2[i][0], m3[i][0]) for i in m2 if m2[i][0] != m3[i][0]]
print(f"rows changed v2->v3: {len(changed)} e.g. {changed[:: max(1, len(changed) // 20)][:20]}", flush=True)
R["v2_v3_changed"] = len(changed)
DECS = {"v2": ExtDecoder(proc.tokenizer, m2, NB_ASR), "v3": ExtDecoder(proc.tokenizer, m3, NB_ASR)}
def prompt():
    try: return asr._build_text_prompt(context="", force_language=None)
    except Exception:
        return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
def gen(wav, max_new=200):
    inputs = proc(text=[prompt()], audio=[wav], return_tensors="pt", padding=True)
    inputs = {k: (v.to("cuda:0").half() if v.is_floating_point() else v.to("cuda:0")) for k, v in inputs.items()}
    with torch.no_grad():
        out = am.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=151643, repetition_penalty=1.05)
    return getattr(out, "sequences", out)[0, inputs["input_ids"].shape[1]:].tolist()
def parse(raw):
    txt = raw.replace("<|im_end|>", "").replace("<|endoftext|>", ""); lang = None
    if "<asr_text>" in txt:
        head, txt = txt.split("<asr_text>", 1); lang = head.replace("language", "").strip()
    return txt.strip(), lang
R["asr_eval"] = {}
for code, rows in TEST.items():
    res = {k: [] for k in DECS}; resw = {k: [] for k in DECS}; ex = []
    for i, r in enumerate(rows):
        seq = gen(r["wav"])
        for k, d in DECS.items():
            h = parse(d.decode(seq, skip_special_tokens=False))[0]
            res[k].append(cer(h, r["transcription"])); resw[k].append(wer(h, r["transcription"]))
            if i == 0: ex.append((k, h))
    R["asr_eval"][code] = {"cer": {k: round(float(np.mean(v)), 4) for k, v in res.items()},
                           "wer": {k: round(float(np.mean(v)), 4) for k, v in resw.items()}, "ref": rows[0]["transcription"], "ex": ex}
    print(code, "CER", R["asr_eval"][code]["cer"], "WER", R["asr_eval"][code]["wer"], flush=True)
    for k, h in ex: print(f"    {k}: {h}", flush=True)
    save()
ind = [c for c in TEST if c != "en"]
R["avg_indic_cer"] = {k: float(np.mean([R["asr_eval"][c]["cer"][k] for c in ind])) for k in DECS}
R["avg_indic_wer"] = {k: float(np.mean([R["asr_eval"][c]["wer"][k] for c in ind])) for k in DECS}
print("average Indic CER", R["avg_indic_cer"], "WER", R["avg_indic_wer"], flush=True); save()
BEST = min(R["avg_indic_cer"], key=R["avg_indic_cer"].get)
def transcribe(wav): return parse(DECS[BEST].decode(gen(wav), skip_special_tokens=False))

# ---- TTS: v3 map + encoding check with the language ids found in 03c ----
try:
    LID = {"as": "id3078", "bn": "id3075", "gu": "id3079", "hi": "id3073", "kn": "id3081", "ml": "id3077", "mr": "id3082",
           "or": "id3076", "pa": "id3080", "ta": "id3072", "te": "id3074"}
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
    torch.cuda.empty_cache()
    t2 = recover_v2(TEXT_E.to(D1), ttok, cands, NB_TTS, batch=8192, log=LOG)
    t3 = recover_v2(TEXT_E.to(D1), ttok, cands3, NB_TTS, batch=8192, log=LOG)
    save_map(t3, f"{WORK}/tts_vocab_map_v3.json")
    ENCS = {"ext2_c90": ExtEncoder(ttok, {i: v for i, v in t2.items() if v[0]}, min_cos=0.90),
            "ext3": ExtEncoder(ttok, {i: v for i, v in t3.items() if v[0]}),
            "ext3_c90": ExtEncoder(ttok, {i: v for i, v in t3.items() if v[0]}, min_cos=0.90)}
    base_ids = tts._tokenize_texts([tts._build_assistant_text("")])[0][0].tolist()
    PRE, SUF = base_ids[:3], base_ids[3:]
    MODE = ["base"]
    _orig_tok = tts._tokenize_texts
    def _tok(texts):
        if MODE[0] == "base": return _orig_tok(texts)
        out = []
        for t in texts:
            m_ = re.match(r"<\|im_start\|>assistant\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n$", t, re.S)
            if not m_: out.append(_orig_tok([t])[0]); continue
            out.append(torch.tensor([PRE + ENCS[MODE[0]].encode(m_.group(1)) + SUF], device=tts.device))
        return out
    tts._tokenize_texts = _tok
    def speak(text, lang, voice="female", seed=0):
        torch.manual_seed(seed)
        item = VoiceClonePromptItem(ref_code=None, ref_spk_embedding=VOICES[voice], x_vector_only_mode=True, icl_mode=False, ref_text=None)
        wavs, sr = tts.generate_voice_clone(text=text, language=lang, voice_clone_prompt=[item], non_streaming_mode=True, max_new_tokens=400)
        return np.asarray(wavs[0], dtype=np.float32), sr
    R["tts"] = {}
    for code in ind:
        rs = sorted(TEST[code], key=lambda r: len(r["transcription"]))
        res = {}
        for mode in ["base", "ext2_c90", "ext3", "ext3_c90"]:
            MODE[0] = mode; cs_ = []
            for j, r in enumerate(rs[1:4]):
                w, sr = speak(r["transcription"], LID[code])
                h, lg = transcribe(librosa.resample(w, orig_sr=sr, target_sr=16000)); cs_.append(cer(h, r["transcription"]))
                if j == 0: sf.write(f"{WORK}/samples/{code}_{mode}.wav", w, sr)
            res[mode] = round(float(np.mean(cs_)), 3)
        R["tts"][code] = res; print("TTS", code, res, flush=True); save()
    R["tts_avg"] = {m: float(np.mean([R["tts"][c][m] for c in ind])) for m in ["base", "ext2_c90", "ext3", "ext3_c90"]}
    R["tts_best_per_lang"] = {c: min(R["tts"][c], key=R["tts"][c].get) for c in ind}
    print("TTS avg", R["tts_avg"], "best per language", R["tts_best_per_lang"], flush=True)
except Exception:
    traceback.print_exc()
json.dump({"asr_decoder": BEST, "tts_avg": R.get("tts_avg"), "tts_best_per_lang": R.get("tts_best_per_lang")}, open(f"{WORK}/swarit_vocab_config_v3.json", "w"), indent=1)
save(); print("DONE")
