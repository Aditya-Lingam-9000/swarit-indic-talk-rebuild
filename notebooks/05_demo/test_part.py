# ================= setup: packages + speech venv (transformers 4.57.6) =================
import glob, json, os, re, subprocess, sys, time, base64, io, urllib.request, unicodedata, traceback
import numpy as np, torch
sys.path.insert(0, "/kaggle/working/swarit_lib")
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); print("$", c[:120], "\n", (r.stdout + r.stderr)[-800:], flush=True)
t0 = time.time()
print("1/3 main env: bitsandbytes + gradio ...", flush=True)
sh("pip install -q -U bitsandbytes 2>&1 | tail -1")
try:
    import gradio
except ImportError:
    sh("pip install -q 'gradio>=5.20,<6' 2>&1 | tail -1")
print("2/3 speech packages: old transformers in a side folder (/tmp/spdeps), used only by the speech process ...", flush=True)
# a venv cannot see Kaggle's dist-packages (no numpy/torch there), so instead: same python, PYTHONPATH=/tmp/spdeps first
SPY, SPDEPS = sys.executable, "/tmp/spdeps"
if not os.path.exists(f"{SPDEPS}/transformers/__init__.py"):
    sh("pip install -q nagisa soynlp einops onnxruntime sox qwen-omni-utils 2>&1 | tail -1")     # harmless for Gemma
    sh(f"pip install -q --no-deps --target {SPDEPS} transformers==4.57.6 'tokenizers>=0.22,<0.23' huggingface-hub==0.36.0 "
       f"accelerate==1.12.0 qwen-asr==0.0.6 qwen-tts==0.1.1 2>&1 | tail -2")
SPENV = dict(os.environ, PYTHONPATH=SPDEPS + os.pathsep + os.environ.get("PYTHONPATH", ""))
r_ = subprocess.run([SPY, "-c", "import transformers, huggingface_hub, qwen_asr, qwen_tts; print('speech side: transformers', "
                     "transformers.__version__, '| hub', huggingface_hub.__version__)"], env=SPENV, capture_output=True, text=True)
print((r_.stdout + r_.stderr)[-1500:], flush=True)
if r_.returncode != 0: raise SystemExit("speech packages failed to import (see above)")
import transformers; print("main env transformers", transformers.__version__, "| setup s", round(time.time() - t0), flush=True)

SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UP = os.path.dirname(glob.glob("/kaggle/input/**/upstream/asr/config.json", recursive=True)[0]).rsplit("/", 1)[0]
MAPS = "/tmp/maps"; os.makedirs(MAPS, exist_ok=True)
for p in glob.glob("/kaggle/input/**/*_vocab_map_v*.json", recursive=True):
    sh(f"cp '{p}' {MAPS}/")
print("vocab maps:", sorted(os.listdir(MAPS)), flush=True)
NG = torch.cuda.device_count()
ADEV, TDEV = "cuda:0", ("cuda:1" if NG > 1 else "cuda:0")
GDEV, DDEV = TDEV, ADEV          # Gemma next to TTS, detector next to ASR
WORK = "/kaggle/working"; E2E = f"{WORK}/e2e"; os.makedirs(E2E, exist_ok=True)

# ================= speech server (ASR + TTS) in its own process =================
SPEECH_CFG = {
    # from k03c (Hungarian assignment of codec language ids on TTS->ASR round-trip CER)
    "tts_lang_ids": {"as": "id3078", "bn": "id3075", "gu": "id3079", "hi": "id3073", "kn": "id3081", "ml": "id3077",
                     "mr": "id3082", "or": "id3076", "pa": "id3080", "ta": "id3072", "te": "id3074"},
    # k03d: vocab v3 (anagram fix) lowers avg Indic ASR CER 0.234 -> 0.207, but v2 is better for as / or
    "asr_map": "v3", "asr_map_per_lang": {"as": "v2", "or": "v2"},
    # k03d: best TTS text encoding per language (TTS -> ASR round-trip CER, 3 sentences each)
    "tts_encoding": "ext3",
    "tts_encoding_per_lang": {"as": "ext2_c90", "bn": "ext3", "gu": "ext3", "hi": "ext3", "kn": "ext2_c90", "ml": "ext3_c90",
                              "mr": "base", "or": "ext3", "pa": "ext3", "ta": "ext2_c90", "te": "ext2_c90"},
}
json.dump(SPEECH_CFG, open("/tmp/speech_cfg.json", "w"))
PORT = 8765
def speech_up():
    try: return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)).get("ok")
    except Exception: return False
SPEECH = None
def start_speech(mode="w"):
    """(re)start the ASR+TTS server in its own session (a notebook 'interrupt' must not kill it) and wait until ready"""
    global SPEECH
    slog = open(f"{WORK}/speech_server.log", mode)
    SPEECH = subprocess.Popen([SPY, "/kaggle/working/swarit_lib/speech_server.py", SW, UP, MAPS, "/tmp/speech_cfg.json", str(PORT), ADEV, TDEV],
                              stdout=slog, stderr=subprocess.STDOUT, env=SPENV, start_new_session=True)
    t0 = time.time()
    while not speech_up():
        if SPEECH.poll() is not None:
            print(open(f"{WORK}/speech_server.log").read()[-4000:]); raise SystemExit("speech server crashed, see log above")
        time.sleep(10)
        if int(time.time() - t0) % 60 < 10: print(f"  waiting for speech server ... {time.time() - t0:.0f}s", flush=True)
    print(f"speech server up in {time.time() - t0:.0f}s", flush=True)
start_speech()
print(open(f"{WORK}/speech_server.log").read()[-1500:], flush=True)
def _post(path, data, headers=None, timeout=900):
    for attempt in range(2):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method="POST", headers=headers or {})
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.URLError as ex:
            if attempt or "refused" not in str(ex).lower(): raise
            print("speech server is down -> restarting it", flush=True); start_speech("a")

def asr_call(wav16):
    return _post("/asr", np.asarray(wav16, np.float32).tobytes(), timeout=600)
def tts_call(text, lang, voice="female", seed=0, fast=True):
    r = _post("/tts", json.dumps({"text": text, "lang": lang, "voice": voice, "seed": seed, "fast": bool(fast)}).encode(),
              {"Content-Type": "application/json"})
    if "error" in r: raise RuntimeError(r["error"])
    w = np.frombuffer(base64.b64decode(r.pop("pcm16_b64")), dtype=np.int16).astype(np.float32) / 32767
    return w, r.pop("sr"), r

# ================= Gemma (reply brain) + detector, in this process (transformers 5.x) =================
from swarit_gemma import SwaritGemma
from swarit_detector import SwaritDetector
UPG = os.path.dirname(glob.glob("/kaggle/input/**/upstream/gemma/config.json", recursive=True)[0])
UPW = os.path.dirname(glob.glob("/kaggle/input/**/upstream/w2v/config.json", recursive=True)[0])
gemma = SwaritGemma(SW, UPG, GDEV, torch.float16, lora_scale=2.0)      # k02b: LoRA scale 2 = best
det = SwaritDetector(SW, UPW, DDEV)
print("Gemma + detector loaded | GPU mem GB", [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(NG)], flush=True)

# ================= the voice-agent pipeline =================
LANG_NAME = {"as": "Assamese", "bn": "Bengali", "en": "English", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam",
             "mr": "Marathi", "or": "Odia", "pa": "Punjabi", "ta": "Tamil", "te": "Telugu"}
SYS = ("You are Swarit, a friendly voice assistant for Indian users (appointments, orders, banking and general help). "
       "Always reply in {lang}, in its native script. Keep it to one or two short spoken sentences. "
       "No lists, no markdown, no emojis.")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
def speakable(t):
    t = re.sub(r"[*#_`>|]+", "", _EMOJI.sub("", t))
    return re.sub(r"\s+", " ", t).strip()
def sentences(t, max_len=180):
    parts = [p.strip() for p in re.split(r"(?<=[।॥.!?])\s+", t) if p.strip()]
    out = []
    for p in parts:
        if out and len(out[-1]) + len(p) < 60: out[-1] += " " + p
        else: out.append(p)
    return out or [t]
def to16k(sr, w):
    w = np.asarray(w)
    if w.dtype.kind == "i": w = w.astype(np.float32) / np.iinfo(w.dtype).max
    if w.ndim > 1: w = w.mean(1)
    if sr != 16000:
        import librosa; w = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=16000)
    return w.astype(np.float32)

def agent_turn(wav16=None, text=None, history=None, voice="female", lang_override=None, fast=True):
    """one conversation turn. returns dict with transcript, language, reply, audio, timings"""
    T, out = {}, {}
    history = history or []
    if wav16 is not None:
        t = time.time(); d = det.analyze(wav16); T["detector"] = time.time() - t; out["detector"] = d
        t = time.time(); a = asr_call(wav16); T["asr"] = time.time() - t
        out["transcript"], out["asr_lang"] = a["text"], a["lang"]
        lang = lang_override or a["lang"] or d["lang"]
    else:
        out["transcript"] = text
        lang = lang_override or ("en" if not re.search(r"[ऀ-෿]", text) else det_lang_from_script(text))
    out["lang"] = lang
    msgs = [{"role": "system", "content": SYS.format(lang=LANG_NAME.get(lang, "the user's language"))}] + history + \
           [{"role": "user", "content": out["transcript"]}]
    t = time.time(); reply = speakable(gemma.generate(msgs, max_new_tokens=90)); T["llm"] = time.time() - t
    out["reply"] = reply
    t = time.time(); chunks = []; sr = 24000; infos = []
    for s in sentences(reply):
        w, sr, info = tts_call(s, lang, voice, fast=fast); chunks += [w, np.zeros(int(0.15 * sr), np.float32)]; infos.append(info)
    T["tts"] = time.time() - t
    out["audio"], out["sr"], out["tts_info"] = np.concatenate(chunks), sr, infos
    out["timings"] = {k: round(v, 2) for k, v in T.items()}; out["timings"]["total"] = round(sum(T.values()), 2)
    out["reply_audio_s"] = round(len(out["audio"]) / sr, 2)
    out["history"] = history + [{"role": "user", "content": out["transcript"]}, {"role": "assistant", "content": reply}]
    return out
SCRIPT_LANG = [("ঀ", "৿", "bn"), ("ઁ", "૿", "gu"), ("ਁ", "੿", "pa"), ("ଁ", "୿", "or"), ("ஂ", "௿", "ta"), ("ఀ", "౿", "te"),
               ("ಀ", "೿", "kn"), ("ഀ", "ൿ", "ml"), ("ऀ", "ॿ", "hi")]
def det_lang_from_script(t):
    for a, b, l in SCRIPT_LANG:
        if any(a <= ch <= b for ch in t): return l
    return "en"
print("pipeline ready", flush=True)

# ================= end-to-end tests (saved to /kaggle/working/e2e) =================
# interactive sessions skip these (~30 min) and go straight to the UI; batch runs (Save & Run All / CLI) run them
import soundfile as sf
INTERACTIVE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '') == 'Interactive'
RUN_TESTS = not INTERACTIVE
FAST = True
if not RUN_TESTS: print('interactive session: skipping end-to-end tests (they run in batch mode)')
else:
    import soundfile as sf
    R = {"tts_speed": {}, "turns": [], "conversation": [], "real_speech": []}
    def saveR(): json.dump(R, open(f"{E2E}/e2e_results.json", "w"), ensure_ascii=False, indent=1)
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
        h, r = norm(h).replace(" ", ""), norm(r).replace(" ", ""); return round(ed(h, r) / max(1, len(r)), 3)
    def back16(w, sr): return to16k(sr, w)

    # 1) TTS speed: HF generate vs fast code-predictor loop (same text, 2 seeds)
    st = "नमस्ते, आपका अपॉइंटमेंट कल सुबह दस बजे के लिए बुक हो गया है।"
    for fast in [False, True]:
        rows = []
        for seed in [0, 1]:
            w, sr, info = tts_call(st, "hi", "female", seed, fast)
            rows.append({"rtf": info["rtf"], "cer": cer(asr_call(back16(w, sr))["text"], st), "audio_s": round(len(w) / sr, 2)})
            sf.write(f"{E2E}/tts_speed_{'fast' if fast else 'hf'}_{seed}.wav", w, sr)
        R["tts_speed"]["fast" if fast else "hf_generate"] = rows; print("TTS", "fast" if fast else "hf", rows, flush=True)
    saveR()
    FAST = bool(np.mean([r["cer"] for r in R["tts_speed"]["fast"]]) <= np.mean([r["cer"] for r in R["tts_speed"]["hf_generate"]]) + 0.1)
    print("use fast TTS loop:", FAST, flush=True)

    # 2) one turn per language: user speech made by TTS (male voice) -> full pipeline (female voice reply)
    USER = {"hi": "नमस्ते, मुझे कल सुबह डॉक्टर का अपॉइंटमेंट चाहिए।",
            "ta": "வணக்கம், நாளை காலை மருத்துவரை பார்க்க நேரம் கிடைக்குமா?",
            "te": "నమస్కారం, నాకు రేపు బ్యాంక్ ఖాతా తెరవాలి, ఏ పత్రాలు కావాలి?",
            "bn": "নমস্কার, আমার অর্ডার এখনও আসেনি, কী করব?",
            "mr": "नमस्कार, मला उद्या सकाळी डॉक्टरांची भेट हवी आहे.",
            "kn": "ನಮಸ್ಕಾರ, ನನ್ನ ಆರ್ಡರ್ ಯಾವಾಗ ಬರುತ್ತದೆ?",
            "ml": "നമസ്കാരം, നാളെ രാവിലെ ഡോക്ടറെ കാണാൻ സമയം കിട്ടുമോ?",
            "gu": "નમસ્તે, મારો ઓર્ડર હજુ સુધી આવ્યો નથી.",
            "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਨੂੰ ਕੱਲ੍ਹ ਸਵੇਰੇ ਡਾਕਟਰ ਨੂੰ ਮਿਲਣਾ ਹੈ।",
            "or": "ନମସ୍କାର, ମୋର ଅର୍ଡର ଏପର୍ଯ୍ୟନ୍ତ ଆସିନାହିଁ।",
            "as": "নমস্কাৰ, মোৰ অৰ্ডাৰটো এতিয়াও অহা নাই।",
            "en": "Hi, I want to check the status of my order."}
    for lang, utt in USER.items():
        try:
            uw, usr, _ = tts_call(utt, lang, "male", 0, FAST); u16 = back16(uw, usr)
            sf.write(f"{E2E}/{lang}_user.wav", uw, usr)
            o = agent_turn(u16, voice="female", fast=FAST)
            sf.write(f"{E2E}/{lang}_reply.wav", o["audio"], o["sr"])
            rb = asr_call(back16(o["audio"], o["sr"]))["text"]
            row = {"lang": lang, "user_text": utt, "transcript": o["transcript"], "transcript_cer": cer(o["transcript"], utt),
                   "asr_lang": o["asr_lang"], "detector": o["detector"], "used_lang": o["lang"], "reply": o["reply"],
                   "reply_roundtrip_cer": cer(rb, o["reply"]), "reply_audio_s": o["reply_audio_s"], "timings": o["timings"]}
        except Exception as ex:
            traceback.print_exc(); row = {"lang": lang, "error": repr(ex)}
        R["turns"].append(row); saveR()
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # 3) a 3-turn Hindi conversation (history kept in the prompt)
    hist = []
    for utt in ["नमस्ते, मुझे कल डॉक्टर से मिलना है।", "सुबह दस बजे ठीक रहेगा।", "मेरा नाम राहुल शर्मा है।"]:
        uw, usr, _ = tts_call(utt, "hi", "male", 0, FAST)
        o = agent_turn(back16(uw, usr), history=hist, fast=FAST); hist = o["history"]
        R["conversation"].append({"user": utt, "transcript": o["transcript"], "reply": o["reply"], "timings": o["timings"]})
        print("USER:", o["transcript"], "\nSWARIT:", o["reply"], o["timings"], flush=True)
    sf.write(f"{E2E}/conversation_last_reply.wav", o["audio"], o["sr"]); saveR()

    # 4) real human speech (FLEURS test) through the full pipeline
    import fsspec, pyarrow.parquet as pq
    for cfg_, lang in [("hi_in", "hi"), ("ta_in", "ta"), ("te_in", "te"), ("bn_in", "bn"), ("en_us", "en")]:
        try:
            url = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg_}/test"))[0]
            with fsspec.open(url, "rb") as fh:
                r = pq.ParquetFile(fh).read_row_group(0, columns=["transcription", "audio"]).to_pylist()[3]
            w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            o = agent_turn(to16k(sr, w), fast=FAST)
            row = {"lang": lang, "ref": r["transcription"], "transcript": o["transcript"], "cer": cer(o["transcript"], r["transcription"]),
                   "detector": o["detector"], "asr_lang": o["asr_lang"], "reply": o["reply"], "timings": o["timings"]}
            sf.write(f"{E2E}/fleurs_{lang}_reply.wav", o["audio"], o["sr"])
        except Exception as ex:
            traceback.print_exc(); row = {"lang": lang, "error": repr(ex)}
        R["real_speech"].append(row); saveR(); print(json.dumps(row, ensure_ascii=False), flush=True)

    # 5) summary
    ok = [t for t in R["turns"] if "error" not in t]
    R["summary"] = {
        "turns_ok": f"{len(ok)}/{len(R['turns'])}",
        "lang_correct_asr": f"{sum(t['asr_lang'] == t['lang'] for t in ok)}/{len(ok)}",
        "lang_correct_detector": f"{sum(t['detector']['lang'] == t['lang'] for t in ok)}/{len(ok)}",
        "mean_transcript_cer": round(float(np.mean([t["transcript_cer"] for t in ok])), 3) if ok else None,
        "mean_reply_roundtrip_cer": round(float(np.mean([t["reply_roundtrip_cer"] for t in ok])), 3) if ok else None,
        "mean_timings": {k: round(float(np.mean([t["timings"][k] for t in ok])), 2) for k in ["detector", "asr", "llm", "tts", "total"]} if ok else None,
        "mean_reply_audio_s": round(float(np.mean([t["reply_audio_s"] for t in ok])), 2) if ok else None,
        "fast_tts": bool(FAST)}
    saveR(); print("SUMMARY", json.dumps(R["summary"], ensure_ascii=False, indent=1), flush=True)


# ================= Gradio demo (only in an interactive session; batch runs stop here) =================
import gradio as gr, threading
LANG_CHOICES = ["Auto"] + [f"{v} ({k})" for k, v in LANG_NAME.items()]
def ui_turn(audio, typed, history, voice, lang_choice):
    try:
        return _ui_turn(audio, typed, history, voice, lang_choice)
    except Exception as ex:
        traceback.print_exc()
        return history or [], history or [], None, {"error": repr(ex)[:500], "hint": "see the notebook output for details"}, None
def _ui_turn(audio, typed, history, voice, lang_choice):
    history = history or []
    override = None if lang_choice == "Auto" else lang_choice.split("(")[-1][:-1]
    if audio is not None:
        sr, w = audio; o = agent_turn(to16k(sr, w), history=history, voice=voice, lang_override=override, fast=FAST)
    elif typed and typed.strip():
        o = agent_turn(text=typed.strip(), history=history, voice=voice, lang_override=override, fast=FAST)
    else:
        return history, history, None, "Say something or type a message.", None
    info = {"language": f"{LANG_NAME.get(o['lang'], o['lang'])} ({o['lang']})", "timings_s": o["timings"], "reply_audio_s": o["reply_audio_s"]}
    if "detector" in o:
        d = o["detector"]; info["detector"] = {"language": d["lang"], "lang_prob": d["lang_prob"], "speech_prob": d["speech_prob"],
                                              "turn_complete_prob": d["turn_complete_prob"]}
    h = o["history"]
    return h, h, (o["sr"], (o["audio"] * 32767).astype(np.int16)), info, None

# ---- hands-free: stream the mic, detect end of turn (silence + Swarit's turn head), reply in the background ----
SESS = {}
LISTEN = "🟢 Listening — just speak"
def _sess(req):
    k = getattr(req, "session_hash", None) or "default"
    if k not in SESS:
        SESS[k] = {"buf": [], "speech_s": 0.0, "sil_s": 0.0, "noise": 0.003, "busy": False, "ignore_until": 0.0,
                   "result": None, "status": LISTEN}
    return SESS[k]
def _bg_turn(s, utt, history, voice, lang_choice):
    r = ui_turn((16000, utt), None, history, voice, lang_choice)
    a = r[2]
    s["ignore_until"] = time.time() + (len(a[1]) / a[0] if a else 0) + 1.5     # do not listen to our own voice
    s["status"] = "🔊 Speaking — mic paused until I finish"
    s["result"], s["busy"] = r, False
def live_chunk(chunk, history, voice, lang_choice, request: gr.Request):
    s = _sess(request)
    if chunk is None: return s["status"]
    sr, w = chunk; w16 = to16k(sr, w)
    if s["busy"] or time.time() < s["ignore_until"]:
        s["buf"], s["speech_s"], s["sil_s"] = [], 0.0, 0.0
        return s["status"]
    dur = len(w16) / 16000; rms = float(np.sqrt(np.mean(w16 ** 2) + 1e-12))
    if rms > max(0.01, 3 * s["noise"]):
        s["buf"].append(w16); s["speech_s"] += dur; s["sil_s"] = 0.0; s["status"] = "🎙️ Hearing you…"
    else:
        s["noise"] = 0.95 * s["noise"] + 0.05 * rms
        if s["speech_s"] > 0: s["buf"].append(w16); s["sil_s"] += dur
        else: s["buf"] = (s["buf"] + [w16])[-2:]          # small pre-roll before speech starts
    if s["speech_s"] >= 0.4 and s["sil_s"] >= 0.8:        # a pause after real speech: ask the turn head
        utt = np.concatenate(s["buf"])
        tc = det.analyze(utt[-48000:])["turn_complete_prob"]
        if tc < 0.5 and s["sil_s"] < 2.5:
            s["status"] = f"⏸️ Pause… waiting (end-of-turn {tc:.2f})"; return s["status"]
        s["buf"], s["speech_s"], s["sil_s"] = [], 0.0, 0.0
        s["busy"], s["status"] = True, f"🤔 Thinking… (end-of-turn {tc:.2f})"
        threading.Thread(target=_bg_turn, args=(s, utt, history, voice, lang_choice), daemon=True).start()
    elif s["speech_s"] == 0 and not s["status"].startswith("🔊"):
        s["status"] = LISTEN
    return s["status"]
def poll(request: gr.Request):
    s = _sess(request)
    if s["status"].startswith("🔊") and time.time() > s["ignore_until"]: s["status"] = LISTEN
    if s["result"] is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), s["status"]
    r, s["result"] = s["result"], None
    return r[0], r[1], r[2], r[3], s["status"]
def reset(request: gr.Request):
    SESS.pop(getattr(request, "session_hash", None) or "default", None)
    return [], [], None, None, LISTEN

with gr.Blocks(title="Swarit Indic Talk demo") as demo:
    gr.Markdown("## Swarit Indic Talk — voice assistant demo\nSpeak in any of 12 languages: Assamese, Bengali, English, Gujarati, "
                "Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu. Swarit transcribes, replies with Gemma, and speaks back.")
    state = gr.State([])
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tab("🎙️ Hands-free"):
                gr.Markdown("Click **Record** once and just talk. Swarit replies when you stop (silence + end-of-turn detector) "
                            "and does not listen while it is speaking. Headphones work best.")
                live = gr.Audio(sources=["microphone"], type="numpy", streaming=True, label="Live microphone")
                status = gr.Textbox(value=LISTEN, label="Status", interactive=False)
            with gr.Tab("Push-to-talk / type"):
                mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Record, then stop")
                typed = gr.Textbox(label="…or type", placeholder="मुझे कल डॉक्टर का अपॉइंटमेंट चाहिए")
                send = gr.Button("Send", variant="primary")
            voice = gr.Radio(["female", "male"], value="female", label="Swarit voice")
            lang = gr.Dropdown(LANG_CHOICES, value="Auto", label="Language")
            clear = gr.Button("New conversation")
        with gr.Column(scale=2):
            try:   # gradio 5 needs type="messages"; gradio 6 removed the argument (messages is the only format)
                chat = gr.Chatbot(type="messages", label="Conversation", height=420)
            except TypeError:
                chat = gr.Chatbot(label="Conversation", height=420)
            out_audio = gr.Audio(label="Swarit says", autoplay=True)
            info = gr.JSON(label="Details (language, detector, time per stage)")
    live.stream(live_chunk, [live, state, voice, lang], [status], stream_every=0.5, time_limit=3600)
    timer = gr.Timer(0.7)
    timer.tick(poll, None, [chat, state, out_audio, info, status])
    send.click(ui_turn, [mic, typed, state, voice, lang], [chat, state, out_audio, info, mic]).then(lambda: "", None, typed)
    mic.stop_recording(ui_turn, [mic, typed, state, voice, lang], [chat, state, out_audio, info, mic])
    clear.click(reset, None, [chat, state, out_audio, info, status])
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "") == "Interactive":
    demo.queue().launch(share=True, debug=False)
    print("Open the public *.gradio.live link printed above. Stop the session when finished.")
else:
    print("batch run: Gradio UI not launched (run interactively to use it)")
print("DONE")
