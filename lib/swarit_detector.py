"""Swarit conversation detector: wav2vec2 XLS-R 300M (custom 4-bit) + vad / turn / language / policy heads.
Verified in k04 v3: dequant = (q - 8) * scale, low nibble first, row-major, group 32 (corr 0.994 with upstream).
Language labels are alphabetical ISO (86.7% on FLEURS), vad class 1 = speech, turn class 1 = complete (last ~0.5 s)."""
import torch, torch.nn.functional as F
from safetensors import safe_open

DET_LANGS = ["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
_PFX = "detector.state_dict."


class SwaritDetector:
    def __init__(self, sw_path, upstream_w2v_dir, device="cuda:0"):
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        f = safe_open(sw_path, "pt", device="cpu")
        self.dev = device

        def deq(name):
            p = f.get_tensor(_PFX + name + ".packed").to(torch.int16)
            s = f.get_tensor(_PFX + name + ".scale").float()
            q = torch.stack([p & 15, (p >> 4) & 15], -1).reshape(-1).float() - 8 - f.get_tensor(_PFX + name + ".zero").item()
            out, g = s.shape
            return (q.reshape(out, g, -1) * s[:, :, None]).reshape(out, -1)

        enc = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(upstream_w2v_dir))
        sd = {}
        for k in f.keys():
            if not k.startswith(_PFX + "encoder."):
                continue
            n = k[len(_PFX + "encoder."):]
            if n.endswith(".packed"):
                sd[n[:-7] + ".weight"] = deq("encoder." + n[:-7])
            elif not (n.endswith(".scale") or n.endswith(".zero")):
                sd[n] = f.get_tensor(k).float()
        enc.load_state_dict(sd, strict=False)
        self.enc = enc.to(device).eval()

        def head(name, quant):
            base = (_PFX + "heads." + name) if quant else ("detector." + name)
            P = {"gamma": f.get_tensor(base + ".gamma").float().to(device),
                 "ll": f.get_tensor(base + ".layer_logits").float().to(device)}
            for lin in ["project", "output"]:
                P[lin + ".w"] = (deq("heads." + name + "." + lin) if quant else f.get_tensor(base + f".{lin}.weight").float()).to(device)
                P[lin + ".b"] = f.get_tensor(base + f".{lin}.bias").float().to(device)
            return P
        self.heads = {"vad": head("vad", True), "turn": head("turn", True), "language": head("language", True),
                      "policy": head("policy_head", False)}

    @torch.no_grad()
    def _hidden(self, wav16k):
        x = torch.as_tensor(wav16k, dtype=torch.float32)
        x = (x - x.mean()) / (x.std() + 1e-7)
        o = self.enc(x[None].to(self.dev), output_hidden_states=True)
        return torch.stack(o.hidden_states[1:], 0)[:, 0]          # [24, T, 1024]

    def _logits(self, H, name, pool):
        P = self.heads[name]
        x = (torch.softmax(P["ll"], 0)[:, None, None] * H).sum(0) * P["gamma"]
        if pool == "last":
            x = x[-25:].mean(0, keepdim=True)
        y = F.relu(x @ P["project.w"].T + P["project.b"]) @ P["output.w"].T + P["output.b"]
        return y.mean(0)                                           # frame-mean of logits

    @torch.no_grad()
    def analyze(self, wav16k):
        """returns dict: lang (iso), lang_prob, speech_prob, turn_complete_prob, policy (9 probs)"""
        H = self._hidden(wav16k)
        lp = torch.softmax(self._logits(H, "language", "mean"), -1)
        i = int(lp.argmax())
        return {"lang": DET_LANGS[i], "lang_prob": round(float(lp[i]), 3),
                "speech_prob": round(float(torch.softmax(self._logits(H, "vad", "mean"), -1)[1]), 3),
                "turn_complete_prob": round(float(torch.softmax(self._logits(H, "turn", "last"), -1)[1]), 3),
                "policy": [round(float(v), 3) for v in torch.softmax(self._logits(H, "policy", "mean"), -1)]}
