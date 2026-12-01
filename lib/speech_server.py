"""Swarit speech server: ASR (Qwen3-ASR 1.7B, fp16) + TTS (Qwen3-TTS 0.6B, fp32) with the recovered vocabularies.
Runs in its own venv (transformers 4.57.6) because Gemma needs transformers 5.x.  Local HTTP on 127.0.0.1:PORT.
  GET  /health                      -> {"ok": true}
  POST /asr   body: float32 PCM 16 kHz  -> {"text", "lang", "lang_name", "seconds"}
  POST /tts   body: json {"text","lang","voice","seed","fast"} -> {"sr", "pcm16_b64", "seconds", "rtf", "lang_id", "encoding"}
usage: python speech_server.py SW_PATH UPSTREAM_DIR MAPS_DIR CONFIG_JSON PORT ASR_DEVICE TTS_DEVICE"""
import base64, glob, json, os, re, sys, threading, time, types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarit_vocab import ExtDecoder, ExtEncoder, load_map, NEW_START  # noqa: E402

SW, UP, MAPS, CFG, PORT, ADEV, TDEV = sys.argv[1:8]
PORT = int(PORT)
cfg = json.load(open(CFG))
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
f = safe_open(SW, "pt", device="cpu")
LOCK = threading.Lock()
NAME2ISO = {"assamese": "as", "bengali": "bn", "english": "en", "gujarati": "gu", "hindi": "hi", "kannada": "kn",
            "malayalam": "ml", "marathi": "mr", "odia": "or", "oriya": "or", "punjabi": "pa", "tamil": "ta", "telugu": "te"}


def log(*a):
    print("[speech]", *a, flush=True)


# ---------------- ASR ----------------
t0 = time.time()
ASR = "/tmp/asr"
if not os.path.exists(f"{ASR}/model.safetensors"):
    os.makedirs(ASR, exist_ok=True)
    os.system(f"cp {UP}/asr/*.json {UP}/asr/merges.txt {ASR}/ && rm -f {ASR}/model.safetensors.index.json")
    c = json.load(open(f"{ASR}/config.json")); c["thinker_config"]["text_config"]["vocab_size"] = 185660
    json.dump(c, open(f"{ASR}/config.json", "w"), indent=1)
    save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("asr.")}, f"{ASR}/model.safetensors", metadata={"format": "pt"})
from qwen_asr import Qwen3ASRModel  # noqa: E402
from qwen_asr.core.transformers_backend import modeling_qwen3_asr as M  # noqa: E402
_o = M.Qwen3ASRAudioAttention.forward


def _attn(self, hidden_states, cu_seqlens=None, attention_mask=None, **kw):
    if attention_mask is None and cu_seqlens is not None and self.config._attn_implementation != "flash_attention_2":
        S = hidden_states.shape[0]
        seg = torch.repeat_interleave(torch.arange(len(cu_seqlens) - 1, device=hidden_states.device), (cu_seqlens[1:] - cu_seqlens[:-1]).long())
        attention_mask = torch.zeros(1, 1, S, S, dtype=hidden_states.dtype, device=hidden_states.device).masked_fill(
            seg[:, None] != seg[None, :], torch.finfo(hidden_states.dtype).min)
    return _o(self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kw)


M.Qwen3ASRAudioAttention.forward = _attn
asr = Qwen3ASRModel.from_pretrained(ASR, dtype=torch.float16, device_map=ADEV, attn_implementation="sdpa")
am, proc = asr.model, asr.processor
# all recovered vocab versions (v2, v3, ...); per-language choice from config (k03d: v3 better except as/or)
DECS = {re.search(r"_(v\d+)\.json$", p_).group(1): ExtDecoder(proc.tokenizer, load_map(p_), len(proc.tokenizer))
        for p_ in sorted(glob.glob(f"{MAPS}/asr_vocab_map_v*.json"))}
ASR_DEFAULT = cfg.get("asr_map") if cfg.get("asr_map") in DECS else max(DECS)
ASR_FOR = {k: v for k, v in cfg.get("asr_map_per_lang", {}).items() if v in DECS}
log(f"ASR ready {time.time() - t0:.0f}s, vocab versions {list(DECS)}, default {ASR_DEFAULT}, per-language {ASR_FOR}")


def asr_prompt():
    try:
        return asr._build_text_prompt(context="", force_language=None)
    except Exception:
        return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"


@torch.no_grad()
def transcribe(wav):
    inputs = proc(text=[asr_prompt()], audio=[wav], return_tensors="pt", padding=True)
    inputs = {k: (v.to(ADEV).half() if v.is_floating_point() else v.to(ADEV)) for k, v in inputs.items()}
    out = am.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=151643, repetition_penalty=1.05)
    seq = getattr(out, "sequences", out)[0, inputs["input_ids"].shape[1]:].tolist()

    def _dec(v):
        t = DECS[v].decode(seq, skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "")
        n = None
        if "<asr_text>" in t:
            head, t = t.split("<asr_text>", 1); n = head.replace("language", "").strip()
        return t.strip(), n
    txt, name = _dec(ASR_DEFAULT)
    v = ASR_FOR.get(NAME2ISO.get((name or "").lower()))
    if v and v != ASR_DEFAULT:
        txt = _dec(v)[0]
    return txt, name


# ---------------- TTS ----------------
t0 = time.time()
TTS = "/tmp/tts"
if not os.path.exists(f"{TTS}/speech_tokenizer/model.safetensors"):
    os.makedirs(f"{TTS}/speech_tokenizer", exist_ok=True)
    os.system(f"cp {UP}/tts/*.json {UP}/tts/merges.txt {TTS}/; cp {UP}/tts/speech_tokenizer/*.json {TTS}/speech_tokenizer/")
    main = {k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.talker.")}
    main.pop("talker.model.text_embedding.weight"); main.pop("talker.model.codec_embedding.weight")
    save_file(main, f"{TTS}/model.safetensors", metadata={"format": "pt"}); del main
    save_file({k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("tts.encoder.") or k.startswith("tts.decoder.")},
              f"{TTS}/speech_tokenizer/model.safetensors", metadata={"format": "pt"})
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem  # noqa: E402
from transformers import DynamicCache  # noqa: E402
tts = Qwen3TTSModel.from_pretrained(TTS, device_map=TDEV, dtype=torch.float32, attn_implementation="sdpa")
tk = tts.model.talker
tk.model.text_embedding = nn.Embedding.from_pretrained(f.get_tensor("tts.talker.model.text_embedding.weight").to(TDEV, torch.float32), freeze=True)
tk.model.codec_embedding = nn.Embedding.from_pretrained(f.get_tensor("tts.talker.model.codec_embedding.weight").to(TDEV, torch.float32), freeze=True)
cl = tts.model.config.talker_config.codec_language_id
for i in range(3072, 3083):
    cl[f"id{i}"] = i
    if f"id{i}" not in tts.model.supported_languages:
        tts.model.supported_languages.append(f"id{i}")
VOICES = {v: f.get_tensor(f"tts.voice_{v}.embedding").float() for v in ["female", "male"]}
ttok = tts.processor.tokenizer if hasattr(tts.processor, "tokenizer") else tts.processor
# encoders: ext{N} / ext{N}_c90 for every recovered TTS vocab version N; plain "ext"/"ext_c90" = latest version
ENC = {}
for p_ in sorted(glob.glob(f"{MAPS}/tts_vocab_map_v*.json")):
    n_ = re.search(r"_v(\d+)\.json$", p_).group(1); m_ = {i: v for i, v in load_map(p_).items() if v[0]}
    ENC[f"ext{n_}"] = ExtEncoder(ttok, m_); ENC[f"ext{n_}_c90"] = ExtEncoder(ttok, m_, min_cos=0.90)
    ENC["ext"], ENC["ext_c90"] = ENC[f"ext{n_}"], ENC[f"ext{n_}_c90"]
_pre = tts._tokenize_texts([tts._build_assistant_text("")])[0][0].tolist()
PRE, SUF = _pre[:3], _pre[3:]
MODE = ["base"]
_orig_tok = tts._tokenize_texts


def _tok(texts):
    if MODE[0] == "base":
        return _orig_tok(texts)
    out = []
    for t in texts:
        m_ = re.match(r"<\|im_start\|>assistant\n(.*)<\|im_end\|>\n<\|im_start\|>assistant\n$", t, re.S)
        if not m_:
            out.append(_orig_tok([t])[0]); continue
        out.append(torch.tensor([PRE + ENC[MODE[0]].encode(m_.group(1)) + SUF], device=tts.device))
    return out


tts._tokenize_texts = _tok

# fast code predictor: same maths as HF generate (temperature, top-k, top-p, sampling) without its per-call overhead
cp = tk.code_predictor
_orig_cp_generate = cp.generate


def _sample(logits, do_sample, top_k, top_p, temperature):
    if not do_sample:
        return logits.argmax(-1)
    logits = logits / max(temperature or 1.0, 1e-5)
    if top_k:
        v = logits.topk(min(top_k, logits.shape[-1]), -1).values[:, -1:]
        logits = logits.masked_fill(logits < v, -float("inf"))
    if top_p is not None and top_p < 1.0:
        s, ix = logits.sort(-1, descending=True)
        cum = s.softmax(-1).cumsum(-1)
        rm = cum - s.softmax(-1) > top_p
        logits = logits.masked_fill(rm.scatter(1, ix, rm), -float("inf"))
    return torch.multinomial(logits.softmax(-1), 1)[:, 0]


@torch.no_grad()
def _fast_cp_generate(inputs_embeds=None, max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9, **kw):
    cache = DynamicCache()
    out = cp(inputs_embeds=inputs_embeds, past_key_values=cache, use_cache=True)
    step, logits, seq = out.generation_steps, out.logits[:, -1, :].float(), []
    for i in range(max_new_tokens):
        tok = _sample(logits, do_sample, top_k, top_p, temperature)
        seq.append(tok)
        if i + 1 == max_new_tokens:
            break
        out = cp(input_ids=tok[:, None], past_key_values=cache, use_cache=True, generation_steps=step)
        step, logits = out.generation_steps, out.logits[:, -1, :].float()
    return types.SimpleNamespace(sequences=torch.stack(seq, 1))


LIDS = cfg.get("tts_lang_ids", {})
ENC_FOR = cfg.get("tts_encoding_per_lang", {})
DEFAULT_ENC = cfg.get("tts_encoding", "ext_c90")
log(f"TTS ready {time.time() - t0:.0f}s; lang ids {LIDS}; encodings {ENC_FOR or DEFAULT_ENC}")


def synth(text, lang, voice="female", seed=0, fast=True):
    if lang == "en" or not re.search(r"[ऀ-෿]", text):
        lid, MODE[0] = "english", "base"
    else:
        lid, MODE[0] = LIDS.get(lang, "auto"), ENC_FOR.get(lang, DEFAULT_ENC)
        if MODE[0] != "base" and MODE[0] not in ENC:
            MODE[0] = "ext_c90"
    cp.generate = _fast_cp_generate if fast else _orig_cp_generate
    torch.manual_seed(seed)
    item = VoiceClonePromptItem(ref_code=None, ref_spk_embedding=VOICES.get(voice, VOICES["female"]), x_vector_only_mode=True,
                                icl_mode=False, ref_text=None)
    max_tok = int(min(1200, 40 + 4 * len(text)))
    wavs, sr = tts.generate_voice_clone(text=text, language=lid, voice_clone_prompt=[item], non_streaming_mode=True, max_new_tokens=max_tok)
    return np.asarray(wavs[0], dtype=np.float32), sr, lid, MODE[0]


# ---------------- HTTP ----------------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send({"ok": True})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            with LOCK:
                t = time.time()
                if self.path == "/asr":
                    text, name = transcribe(np.frombuffer(body, dtype=np.float32))
                    iso = NAME2ISO.get((name or "").lower())
                    self._send({"text": text, "lang": iso, "lang_name": name, "seconds": round(time.time() - t, 3)})
                elif self.path == "/tts":
                    r = json.loads(body)
                    w, sr, lid, enc = synth(r["text"], r.get("lang", "hi"), r.get("voice", "female"), r.get("seed", 0), r.get("fast", True))
                    dt = time.time() - t
                    pcm = (np.clip(w, -1, 1) * 32767).astype(np.int16).tobytes()
                    self._send({"sr": sr, "pcm16_b64": base64.b64encode(pcm).decode(), "seconds": round(dt, 3),
                                "rtf": round(dt / max(0.05, len(w) / sr), 3), "lang_id": lid, "encoding": enc})
                else:
                    self._send({"error": "unknown path"}, 404)
        except Exception as ex:
            import traceback; traceback.print_exc()
            self._send({"error": repr(ex)}, 500)


log(f"listening on 127.0.0.1:{PORT}")
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
