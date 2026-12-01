
D1 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"

# ================= k03c: vocab recovery v2 (hub fix), ASR decode comparison, TTS language-id map ================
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
# ---- ASR: recover vocab two ways ----
from collections import Counter
E = am.thinker.model.embed_tokens.weight.detach()
LOG = lambda s: print(s, flush=True)
t0 = time.time(); m1 = recover(E, proc.tokenizer, cands, NB_ASR, batch=8192, log=LOG)
hub = Counter(v[0] for v in m1.values()).most_common(8)
print(f"v1 {time.time() - t0:.0f}s | most repeated strings: {hub}", flush=True)
R["asr_v1_hubs"] = hub
t0 = time.time(); m2 = recover_v2(E, proc.tokenizer, cands, NB_ASR, batch=8192, log=LOG)
c2 = np.array([v[1] for v in m2.values()])
print(f"v2 {time.time() - t0:.0f}s | cos q10/50/90 {np.quantile(c2, [.1, .5, .9]).round(4)}", flush=True)
save_map(m2, f"{WORK}/asr_vocab_map_v2.json")
R["asr_v2"] = {"cos_q": np.quantile(c2, [.1, .25, .5, .75, .9]).round(4).tolist(), "assigned": sum(1 for v in m2.values() if v[0])}
print("v2 examples:", [(i, m2[i]) for i in list(m2)[:: len(m2) // 15]], flush=True)
MAPS = {"v1": m1, "v2": m2, "v2_c85": filter_map(m2, .85), "v2_c90": filter_map(m2, .90)}
DECS = {k: ExtDecoder(proc.tokenizer, v, NB_ASR) for k, v in MAPS.items()}
save()

# ---- ASR: compare decoders + base-vocab-only decoding ----
from transformers import LogitsProcessor, LogitsProcessorList
class NoNewTokens(LogitsProcessor):
    def __call__(self, input_ids, scores):
        scores[:, NEW_START:] = -float("inf"); return scores
def prompt():
    try: return asr._build_text_prompt(context="", force_language=None)
    except Exception:
        return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
def gen(wav, mask=False, max_new=200):
    inputs = proc(text=[prompt()], audio=[wav], return_tensors="pt", padding=True)
    inputs = {k: (v.to("cuda:0").half() if v.is_floating_point() else v.to("cuda:0")) for k, v in inputs.items()}
    kw = {"logits_processor": LogitsProcessorList([NoNewTokens()])} if mask else {}
    with torch.no_grad():
        out = am.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=151643, repetition_penalty=1.05, **kw)
    return getattr(out, "sequences", out)[0, inputs["input_ids"].shape[1]:].tolist()
def parse(raw):
    txt = raw.replace("<|im_end|>", "").replace("<|endoftext|>", ""); lang = None
    if "<asr_text>" in txt:
        head, txt = txt.split("<asr_text>", 1); lang = head.replace("language", "").strip()
    return txt.strip(), lang

R["asr_eval"] = {}
for code, rows in TEST.items():
    res = {k: [] for k in list(MAPS) + ["masked"]}; newfrac = []; ex = []
    for i, r in enumerate(rows):
        seq = gen(r["wav"]); newfrac.append(np.mean([t >= NEW_START for t in seq]) if seq else 0)
        hyps = {k: parse(d.decode(seq, skip_special_tokens=False))[0] for k, d in DECS.items()}
        hyps["masked"] = parse(proc.tokenizer.decode(gen(r["wav"], mask=True), skip_special_tokens=False))[0]
        for k, h in hyps.items(): res[k].append(cer(h, r["transcription"]))
        if i < 2: ex.append({"ref": r["transcription"], **{k: hyps[k] for k in ["v1", "v2", "v2_c90", "masked"]}})
    R["asr_eval"][code] = {"cer": {k: round(float(np.mean(v)), 4) for k, v in res.items()}, "new_token_frac": round(float(np.mean(newfrac)), 3), "examples": ex}
    print(code, R["asr_eval"][code]["cer"], "new-token share", R["asr_eval"][code]["new_token_frac"], flush=True)
    for e in ex[:1]:
        for k, v in e.items(): print(f"    {k:7s}: {v}", flush=True)
    save()
ind = [c for c in TEST if c != "en"]
avg = {k: float(np.mean([R["asr_eval"][c]["cer"][k] for c in ind])) for k in list(MAPS) + ["masked"]}
BEST = min(avg, key=avg.get); R["asr_avg_indic_cer"] = avg; R["asr_best"] = BEST
print("average Indic CER per decoder:", {k: round(v, 3) for k, v in avg.items()}, "-> best:", BEST, flush=True); save()
def transcribe(wav):
    if BEST == "masked": return parse(proc.tokenizer.decode(gen(wav, mask=True), skip_special_tokens=False))
    return parse(DECS[BEST].decode(gen(wav), skip_special_tokens=False))

# ---- TTS (fp32): vocab v2, encoding comparison, language-id map ----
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
    torch.cuda.empty_cache()
    t0 = time.time(); tmap = recover_v2(TEXT_E.to(D1), ttok, cands, NB_TTS, batch=8192, log=LOG)
    save_map(tmap, f"{WORK}/tts_vocab_map_v2.json")
    ct = np.array([v[1] for v in tmap.values()]); R["tts_v2"] = {"cos_q": np.quantile(ct, [.1, .25, .5, .75, .9]).round(4).tolist()}
    print(f"TTS v2 {time.time() - t0:.0f}s | cos q10/50/90 {np.quantile(ct, [.1, .5, .9]).round(4)}", flush=True)
    sa = {v[0] for v in m2.values() if v[0]}; st = {v[0] for v in tmap.values() if v[0]}
    R["asr_tts_string_overlap_v2"] = [len(sa & st), len(st)]; print("ASR/TTS v2 string overlap", len(sa & st), "of", len(st), flush=True)
    ENCS = {"ext": ExtEncoder(ttok, {i: v for i, v in tmap.items() if v[0]}), "ext_c90": ExtEncoder(ttok, {i: v for i, v in tmap.items() if v[0]}, min_cos=0.90)}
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
    def rt(text, lang, voice="female"):
        t = time.time(); w, sr = speak(text, lang, voice); dt = time.time() - t
        h, lg = transcribe(librosa.resample(w, orig_sr=sr, target_sr=16000))
        return cer(h, text), h, lg, w, sr, dt / max(0.1, len(w) / sr)
    MODE[0] = "base"
    c_, h, lg, w, sr, rtf = rt("Hello, your appointment is booked for tomorrow at ten in the morning.", "english")
    print(f"EN round trip cer {c_:.3f} rtf {rtf:.2f}: {h}", flush=True); sf.write(f"{WORK}/samples/en_english_female.wav", w, sr)
    R["tts_en"] = {"cer": c_, "hyp": h, "rtf": rtf}; save()
    sent = {c: sorted(TEST[c], key=lambda r: len(r["transcription"]))[1]["transcription"] for c in ind}
    R["tts_enc_compare"] = {}
    for code, text in sent.items():
        res = {}
        for mode in ["base", "ext", "ext_c90"]:
            MODE[0] = mode; c_, h, lg, w, sr, rtf = rt(text, "auto")
            res[mode] = {"cer": round(c_, 3), "hyp": h, "lang": lg, "rtf": round(rtf, 2)}
        R["tts_enc_compare"][code] = res; print(code, {k: v["cer"] for k, v in res.items()}, flush=True); save()
    encavg = {m: float(np.mean([v[m]["cer"] for v in R["tts_enc_compare"].values()])) for m in ["base", "ext", "ext_c90"]}
    MODE[0] = min(encavg, key=encavg.get); R["tts_encoding"] = MODE[0]; R["tts_enc_avg"] = encavg
    print("TTS encoding avg CER", encavg, "-> using", MODE[0], flush=True)
    IDS = ["auto"] + [f"id{i}" for i in range(3072, 3083)]
    Mx = {}
    for code, text in sent.items():
        Mx[code] = {}
        for lid in IDS:
            try: Mx[code][lid] = round(rt(text, lid)[0], 3)
            except Exception as ex: Mx[code][lid] = 9.0; print("fail", code, lid, ex)
        print(f"{code}: {Mx[code]}", flush=True); R["tts_lang_matrix"] = Mx; save()
    from scipy.optimize import linear_sum_assignment
    C = np.array([[Mx[c][l] for l in IDS[1:]] for c in ind]); ri, ci = linear_sum_assignment(C)
    LID = {ind[r]: IDS[1:][k] for r, k in zip(ri, ci)}
    R["tts_lang_ids_assignment"] = LID; print("language -> codec id (one id per language):", LID, flush=True)
    R["tts_best"] = {}
    for code, text in sent.items():
        cand = {"assigned": LID[code], "auto": "auto"}
        for voice in ["female", "male"]:
            best = None
            for tag, lid in cand.items():
                c_, h, lg, w, sr, rtf = rt(text, lid, voice)
                if best is None or c_ < best[0]: best = (c_, lid, h, w, sr, rtf)
            sf.write(f"{WORK}/samples/{code}_{voice}.wav", best[3], best[4])
            R["tts_best"][f"{code}_{voice}"] = {"id": best[1], "cer": round(best[0], 3), "rtf": round(best[5], 2), "hyp": best[2]}
        print(code, R["tts_best"][f"{code}_female"], flush=True); save()
except Exception:
    traceback.print_exc()
json.dump({"asr_decoder": BEST, "tts_encoding": R.get("tts_encoding"), "tts_lang_ids": R.get("tts_lang_ids_assignment")},
          open(f"{WORK}/swarit_vocab_config.json", "w"), indent=1)
save(); print("max mem", [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]); print("DONE")
