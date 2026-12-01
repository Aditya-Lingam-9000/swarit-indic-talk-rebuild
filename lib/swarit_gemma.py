"""Load the Swarit v1 response model (Gemma 4 E4B text tower) from the combined release safetensors.

Findings this relies on (verified on Kaggle, see k02 logs):
  * base linears: standard bitsandbytes NF4 + double-quant serialization -> loads via transformers quantization_config
  * per-layer embeddings (PLE): custom int4, low nibble first, value = (nibble - 8) * scale[token, layer]  (corr 0.989 vs upstream)
    ScaledEmbedding multiplies by sqrt(256) = 16 (stored embed_scale = 16)
  * LoRA: unmerged rank-16 adapter on q/k/v/o/gate/up/down, applied with forward hooks; scale = alpha/r is NOT in the
    release, chosen empirically.
Requires transformers >= 5.5.4 (Gemma 4) and bitsandbytes.
"""
import glob, json, os, time
import torch, torch.nn as nn

P = "response.model.language_model."


class Int4PLE(nn.Module):
    def __init__(self, packed, scales, mult, out_dtype):
        super().__init__()
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.mult, self.out_dtype = mult, out_dtype

    def forward(self, ids):
        shp = ids.shape
        flat = ids.reshape(-1)
        p = self.packed[flat].to(torch.int16)
        q = torch.stack([p & 15, (p >> 4) & 15], -1).reshape(flat.shape[0], 42, 256).float() - 8.0
        out = q * (self.scales[flat].float() * self.mult)[:, :, None]
        return out.reshape(*shp, 42 * 256).to(self.out_dtype)


def _safe_mlp_forward(self, x):
    # fp16-safe Gemma MLP: gate*up in fp32, clamp before down_proj (Gemma E2B/E4B overflow in fp16 otherwise)
    g = self.gate_proj(x).float()
    u = self.up_proj(x).float()
    h = (self.act_fn(g) * u).clamp_(-60000, 60000).to(x.dtype)
    return torch.nan_to_num(self.down_proj(h), nan=0.0, posinf=60000, neginf=-60000)


def build_text_ckpt(sw_path, upstream_gemma_dir, out_dir, compute_dtype="float16"):
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(f"{upstream_gemma_dir}/config.json"))["text_config"]
    cfg.update(model_type="gemma4_text", architectures=["Gemma4ForCausalLM"], vocab_size_per_layer_input=1)
    cfg["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                  "bnb_4bit_use_double_quant": True, "bnb_4bit_quant_storage": "uint8",
                                  "bnb_4bit_compute_dtype": compute_dtype}
    json.dump(cfg, open(f"{out_dir}/config.json", "w"), indent=1)
    for fn in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
        os.system(f"cp {upstream_gemma_dir}/{fn} {out_dir}/")
    if not os.path.exists(f"{out_dir}/model.safetensors"):
        f = safe_open(sw_path, "pt", device="cpu")
        sd = {k.replace(P, "model."): f.get_tensor(k) for k in f.keys() if k.startswith(P) and "embed_tokens_per_layer" not in k}
        save_file(sd, f"{out_dir}/model.safetensors", metadata={"format": "pt"})


class SwaritGemma:
    def __init__(self, sw_path, upstream_gemma_dir, device="cuda:0", dtype=torch.float16, lora_scale=4.0,
                 work_dir="/tmp/gemma_text"):
        from safetensors import safe_open
        from transformers import AutoTokenizer, Gemma4ForCausalLM
        import transformers.models.gemma4.modeling_gemma4 as MG
        import bitsandbytes as bnb
        t0 = time.time()
        cd = "float16" if dtype == torch.float16 else "float32"
        build_text_ckpt(sw_path, upstream_gemma_dir, work_dir + "_" + cd, cd)
        wd = work_dir + "_" + cd
        if dtype == torch.float16:
            MG.Gemma4TextMLP.forward = _safe_mlp_forward
        self.tok = AutoTokenizer.from_pretrained(wd)
        self.model = Gemma4ForCausalLM.from_pretrained(wd, dtype=dtype, device_map={"": device}, attn_implementation="sdpa").eval()
        self.dev, self.dtype = torch.device(device), dtype
        f = safe_open(sw_path, "pt", device="cpu")
        self.model.model.embed_tokens_per_layer = Int4PLE(
            f.get_tensor(P + "embed_tokens_per_layer.packed").to(self.dev),
            f.get_tensor(P + "embed_tokens_per_layer.scales").to(self.dev),
            f.get_tensor(P + "embed_tokens_per_layer.embed_scale").float().item(), dtype)
        for m in self.model.modules():
            if isinstance(m, bnb.nn.Linear4bit):
                m.compute_dtype = dtype
                try:
                    m.weight.quant_state.dtype = dtype
                except Exception:
                    pass
        # LoRA hooks
        self.lora_scale = lora_scale
        self._hooks = []
        LP = "response.base_model.model."
        n = 0
        for k in f.keys():
            if k.startswith(LP) and k.endswith("lora_A.weight"):
                name = k[len(LP):-len(".lora_A.weight")]
                A = f.get_tensor(k).to(self.dev, dtype)
                B = f.get_tensor(k.replace("lora_A", "lora_B")).to(self.dev, dtype)
                mod = self.model.model.get_submodule(name)
                self._hooks.append(mod.register_forward_hook(self._make_hook(A, B)))
                n += 1
        self.n_lora = n
        self.load_seconds = time.time() - t0

    def _make_hook(self, A, B):
        def hook(mod, inp, out):
            s = self.lora_scale
            if s == 0:
                return out
            return out + (s * ((inp[0].to(A.dtype) @ A.T) @ B.T)).to(out.dtype)
        return hook

    def chat_ids(self, messages):
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True).to(self.dev)

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=96, do_sample=False, temperature=0.7, top_p=0.95, streamer=None):
        ids = self.chat_ids(messages)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, streamer=streamer)
        if do_sample:
            kw.update(temperature=temperature, top_p=top_p)
        out = self.model.generate(**ids, **kw)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def nll(self, text=None, ids=None, score_from=0):
        if ids is None:
            ids = self.tok(text, return_tensors="pt").input_ids.to(self.dev)
        logits = self.model(ids).logits.float()
        lp = torch.log_softmax(logits[0, :-1], -1)
        tgt = ids[0, 1:]
        tok_nll = -lp.gather(1, tgt[:, None])[:, 0]
        return tok_nll[max(0, score_from - 1):].mean().item()
