
D1 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"

# ================= k02b test: perplexity sanity, fp16 vs fp32, LoRA scale scan =================
import subprocess, glob, math, json, time, traceback
print(subprocess.run("pip install -q -U bitsandbytes 2>&1 | tail -1", shell=True, capture_output=True, text=True).stdout)
SW = glob.glob("/kaggle/input/**/swarit-indic-talk-v1.safetensors", recursive=True)[0]
UPG = os.path.dirname(glob.glob("/kaggle/input/**/upstream/gemma/config.json", recursive=True)[0])
R = {}
def save(): json.dump(R, open("/kaggle/working/gemma_tune.json", "w"), ensure_ascii=False, indent=1)

g32 = SwaritGemma(SW, UPG, "cuda:0", torch.float32, lora_scale=0.0)
g16 = SwaritGemma(SW, UPG, D1, torch.float16, lora_scale=0.0)
print("load s", round(g32.load_seconds), round(g16.load_seconds), "lora", g16.n_lora,
      "mem", round(torch.cuda.memory_allocated(0) / 1e9, 2), round(torch.cuda.memory_allocated(int(D1[-1])) / 1e9, 2), flush=True)

# 1) perplexity sanity: tokenization + manual NLL + labels path
txt = "The clinic is open from nine in the morning to six in the evening. You can book an appointment by calling the front desk."
ids = g32.tok(txt, return_tensors="pt").input_ids
print("ids head", ids[0, :6].tolist(), "bos", g32.tok.bos_token_id, "| tokens", g32.tok.convert_ids_to_tokens(ids[0, :8]), flush=True)
with torch.no_grad():
    lab = g32.model(ids.to(g32.dev), labels=ids.to(g32.dev)).loss.item()
print("labels-path loss", lab, "| manual nll fp32", g32.nll(txt), "| manual nll fp16", g16.nll(txt), flush=True)
with torch.no_grad():
    o = g32.model(ids.to(g32.dev), use_cache=True)
    lp = torch.log_softmax(o.logits[0, :-1].float(), -1); t = ids[0, 1:].to(g32.dev)
    print("manual nll with use_cache=True", -lp.gather(1, t[:, None]).mean().item(), flush=True)
    # incremental: feed tokens one by one with cache to compare with full-sequence forward
    from transformers import DynamicCache
    cache = DynamicCache(config=g32.model.config); nl = []
    for i in range(ids.shape[1] - 1):
        oi = g32.model(ids[:, i:i + 1].to(g32.dev), past_key_values=cache, use_cache=True)
        nl.append(-torch.log_softmax(oi.logits[0, -1].float(), -1)[ids[0, i + 1]].item())
    print("incremental (cached) nll", sum(nl) / len(nl), flush=True)
R["ppl_sanity"] = {"labels_loss": lab, "incremental_nll": sum(nl) / len(nl)}
save()

# 2) fp16 vs fp32 agreement + speed
msgs = [{"role": "user", "content": "मुझे कल सुबह डॉक्टर का अपॉइंटमेंट चाहिए।"}]
for g in (g32, g16):
    g.lora_scale = 4.0
outs = {}
for name, g in (("fp32", g32), ("fp16", g16)):
    torch.cuda.synchronize(); t = time.time()
    r = g.generate(msgs, max_new_tokens=60)
    torch.cuda.synchronize(); dt = time.time() - t
    n = len(g.tok(r).input_ids)
    outs[name] = r; print(f"{name}: {n / dt:.1f} tok/s | {r!r}", flush=True)
    R[f"speed_{name}"] = round(n / dt, 2)
with torch.no_grad():
    i32 = g32.chat_ids(msgs)["input_ids"]
    l32 = g32.model(i32).logits[0, -1].float().cpu(); l16 = g16.model(i32.to(g16.dev)).logits[0, -1].float().cpu()
print("last-token logit max abs diff fp16 vs fp32", (l32 - l16).abs().max().item(), "| argmax equal", l32.argmax() == l16.argmax(),
      "| any nan fp16", torch.isnan(l16).any().item(), flush=True)
R["fp16_vs_fp32"] = {"max_abs_logit_diff": (l32 - l16).abs().max().item(), "outs": outs}
save()
del g32; torch.cuda.empty_cache()

# 3) LoRA scale scan on fp16 model
SYS = "You are Swarit, a helpful voice assistant. Reply briefly in the user's language."
DLG = [
    [{"role": "user", "content": "मुझे कल सुबह डॉक्टर का अपॉइंटमेंट चाहिए।"}],
    [{"role": "user", "content": "Hi, I want to check the status of my order."}],
    [{"role": "user", "content": "நாளை மருத்துவரை பார்க்க நேரம் கிடைக்குமா?"}],
    [{"role": "user", "content": "আমার অর্ডার এখনও আসেনি, কী করব?"}],
    [{"role": "user", "content": "నాకు రేపు బ్యాంక్ ఖాతా తెరవాలి, ఏ పత్రాలు కావాలి?"}],
    [{"role": "user", "content": "मुझे कल डॉक्टर से मिलना है।"}, {"role": "assistant", "content": "ज़रूर, कल आप किस समय आना चाहेंगे?"},
     {"role": "user", "content": "सुबह दस बजे ठीक रहेगा।"}],
    [{"role": "system", "content": SYS}, {"role": "user", "content": "ನನ್ನ ಆರ್ಡರ್ ಯಾವಾಗ ಬರುತ್ತದೆ?"}],
]
R["scan"] = {}
for s in [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]:
    g16.lora_scale = s
    rs = []
    for d in DLG:
        try:
            rs.append(g16.generate(d, max_new_tokens=70))
        except Exception as ex:
            rs.append(f"ERR {ex}")
    # NLL of short voice-agent style replies (hand-written, unknown to training) as a weak signal
    probe = g16.tok.apply_chat_template(DLG[5] + [{"role": "assistant", "content": "ठीक है, कल सुबह दस बजे के लिए आपका अपॉइंटमेंट बुक कर दिया है। आपका नाम क्या है?"}], tokenize=False)
    ptxt = g16.tok.apply_chat_template(DLG[5], tokenize=False, add_generation_prompt=True)
    pid = g16.tok(probe, return_tensors="pt", add_special_tokens=False).input_ids.to(g16.dev)
    start = len(g16.tok(ptxt, add_special_tokens=False).input_ids)
    nll = g16.nll(ids=pid, score_from=start)
    R["scan"][str(s)] = {"replies": rs, "reply_nll": round(nll, 4), "avg_len_chars": sum(map(len, rs)) / len(rs)}
    print(f"\n===== scale {s} | handwritten-reply NLL {nll:.3f} | avg chars {R['scan'][str(s)]['avg_len_chars']:.0f}", flush=True)
    for d, r in zip(DLG, rs):
        print(f"  {d[-1]['content'][:40]!r} -> {r!r}", flush=True)
    save()
print("max mem", round(torch.cuda.max_memory_allocated(int(D1[-1])) / 1e9, 2)); print("DONE")
