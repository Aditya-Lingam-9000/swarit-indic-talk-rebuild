"""Recover the unreleased vocabulary extension of the Swarit ASR / TTS models from their embeddings.

Observation (k03): new-token embedding rows (ids >= 151936) are close (cos ~0.9+) to the MEAN of the base-vocab
embeddings of some real Indic string's base tokenization -> the new tokens were almost certainly initialized as the
mean of their base sub-token embeddings and then fine-tuned.  So for each new row we search a large pool of candidate
strings and keep the best match.  This gives (id -> string) maps used to decode ASR output and to encode TTS input.
"""
import io, json, re, unicodedata, urllib.request
import numpy as np, torch, torch.nn as nn

NEW_START = 151936
INDIC_RE = re.compile(r"[ऀ-෿]")


def fleurs_urls(cfg, split):
    return json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/google/fleurs/parquet/{cfg}/{split}"))


def fleurs_texts(cfgs, splits=("train", "validation", "test")):
    import fsspec, pyarrow.parquet as pq
    out = []
    for cfg in cfgs:
        for sp in splits:
            try:
                for url in fleurs_urls(cfg, sp):
                    with fsspec.open(url, "rb") as fh:
                        t = pq.ParquetFile(fh).read(columns=["transcription", "raw_transcription"]).to_pydict()
                    out += t["transcription"] + t["raw_transcription"]
            except Exception as ex:
                print("fleurs text fail", cfg, sp, ex)
    return out


def build_candidates(texts, extra_tokens=(), max_sub=12):
    words = {}
    for s in texts:
        s = unicodedata.normalize("NFC", s)
        for w in s.split():
            words[w] = words.get(w, 0) + 1
            w2 = "".join(ch for ch in w if not unicodedata.category(ch).startswith("P"))
            if w2 and w2 != w:
                words[w2] = words.get(w2, 0) + 1
    cands = set(extra_tokens)
    for w in words:
        L = len(w)
        for a in range(L):
            for b in range(a + 1, min(L, a + max_sub) + 1):
                sub = w[a:b]
                cands.add(sub)
                if a == 0:
                    cands.add(" " + sub)
    return [c for c in cands if c.strip()], len(words)


@torch.no_grad()
def recover(E, base_tok, cands, n_base, new_start=NEW_START, batch=16384, log=print):
    """E: [V, d] embedding (any device). returns dict id -> (string, cos, margin)"""
    dev = E.device
    En = E.float()
    new = nn.functional.normalize(En[new_start:], dim=1).half()
    enc = base_tok(cands, add_special_tokens=False).input_ids
    keep = [(c, ids) for c, ids in zip(cands, enc) if 2 <= len(ids) <= 32 and max(ids) < n_base]
    log(f"candidates multi-token: {len(keep)}")
    bag = nn.EmbeddingBag.from_pretrained(En[:n_base], mode="mean", freeze=True)
    best1 = torch.full((len(new),), -2.0, device=dev); best2 = best1.clone()
    idx1 = torch.zeros(len(new), dtype=torch.long, device=dev)
    for s in range(0, len(keep), batch):
        chunk = keep[s:s + batch]
        flat = torch.tensor([i for _, ids in chunk for i in ids], device=dev)
        offs = torch.tensor([0] + list(np.cumsum([len(ids) for _, ids in chunk])[:-1]), device=dev)
        cv = nn.functional.normalize(bag(flat, offs), dim=1).half()
        sim = (new @ cv.T).float()
        v, ix = sim.topk(2, dim=1)
        # merge top-2 lists
        allv = torch.cat([best1[:, None], best2[:, None], v], 1)
        alli = torch.cat([idx1[:, None], torch.full_like(idx1[:, None], -1), ix + s], 1)
        order = allv.argsort(1, descending=True)
        best1 = allv.gather(1, order[:, :1])[:, 0]; best2 = allv.gather(1, order[:, 1:2])[:, 0]
        idx1 = alli.gather(1, order[:, :1])[:, 0]
    out = {}
    for j in range(len(new)):
        out[new_start + j] = (keep[int(idx1[j])][0], round(best1[j].item(), 4), round((best1[j] - best2[j]).item(), 4))
    return out


class ExtDecoder:
    """decode ids that mix base-vocab ids and recovered new ids"""
    def __init__(self, base_tok, vocab_map, n_base):
        self.tok, self.map, self.n_base = base_tok, vocab_map, n_base

    def decode(self, ids, skip_special_tokens=True):
        out, run = [], []
        for i in ids:
            if i >= NEW_START:
                if run:
                    out.append(self.tok.decode(run, skip_special_tokens=skip_special_tokens)); run = []
                out.append(self.map.get(i, ("",))[0])
            elif i < self.n_base:
                run.append(i)
        if run:
            out.append(self.tok.decode(run, skip_special_tokens=skip_special_tokens))
        return "".join(out)


class ExtEncoder:
    """approximate tokenizer: greedy longest match over recovered strings (per pre-tokenized word, with its leading
    space), base BPE for anything not covered."""
    def __init__(self, base_tok, vocab_map, min_cos=0.0, max_len=24):
        self.tok = base_tok
        self.s2i = {}
        for i, (s, c, m) in vocab_map.items():
            if c >= min_cos and (s not in self.s2i or c > self.s2i[s][1]):
                self.s2i[s] = (i, c)
        self.max_len = max_len

    def encode_word(self, w):
        ids, pos, pending = [], 0, ""
        while pos < len(w):
            hit = None
            for L in range(min(self.max_len, len(w) - pos), 0, -1):
                if w[pos:pos + L] in self.s2i:
                    hit = w[pos:pos + L]; break
            if hit is None:
                pending += w[pos]; pos += 1; continue
            if pending:
                ids += self.tok(pending, add_special_tokens=False).input_ids; pending = ""
            ids.append(self.s2i[hit][0]); pos += len(hit)
        if pending:
            ids += self.tok(pending, add_special_tokens=False).input_ids
        return ids

    def encode(self, text):
        text = unicodedata.normalize("NFC", text)
        parts = re.findall(r" ?[^\s]+|\s+", text)
        ids = []
        for p in parts:
            if INDIC_RE.search(p):
                ids += self.encode_word(p)
            else:
                ids += self.tok(p, add_special_tokens=False).input_ids
        return ids


def save_map(m, path):
    json.dump({str(k): v for k, v in m.items()}, open(path, "w"), ensure_ascii=False)


def load_map(path):
    return {int(k): tuple(v) for k, v in json.load(open(path)).items()}


@torch.no_grad()
def recover_v2(E, base_tok, cands, n_base, new_start=NEW_START, K=16, hub_k=10, batch=16384, log=print):
    """v2 = v1 + two fixes for the 'hub' problem seen in k03b (one junk string won thousands of rows):
    (1) CSLS hub penalty: score = 2*cos - r_row - r_cand, r = mean cos of the hub_k nearest neighbours on the other side
    (2) one string per token: a vocabulary never holds the same string twice, so rows are assigned greedily
        (best score first) to a string not yet taken.  Rows left without a string decode to ''.
    returns dict id -> (string, cos, csls)"""
    dev = E.device
    En = E.float()
    new = nn.functional.normalize(En[new_start:], dim=1).half()
    N = len(new)
    enc = base_tok(cands, add_special_tokens=False).input_ids
    keep = [(c, ids) for c, ids in zip(cands, enc) if 2 <= len(ids) <= 32 and max(ids) < n_base]
    log(f"v2 candidates multi-token: {len(keep)}")
    bag = nn.EmbeddingBag.from_pretrained(En[:n_base], mode="mean", freeze=True)

    def cvec(s):
        chunk = keep[s:s + batch]
        flat = torch.tensor([i for _, ids in chunk for i in ids], device=dev)
        offs = torch.tensor([0] + list(np.cumsum([len(ids) for _, ids in chunk])[:-1]), device=dev)
        return nn.functional.normalize(bag(flat, offs), dim=1).half()

    rc = torch.empty(len(keep), device=dev)
    tv = torch.full((N, hub_k), -2.0, device=dev)
    for s in range(0, len(keep), batch):
        sim = (new @ cvec(s).T).float()
        rc[s:s + sim.shape[1]] = sim.topk(min(hub_k, N), dim=0).values.mean(0)
        tv = torch.cat([tv, sim.topk(hub_k, dim=1).values], 1).topk(hub_k, dim=1).values
    rx = tv.mean(1)
    log(f"v2 pass1 done | hub score r_cand q50/q99/max {torch.quantile(rc[:1000000].float(), torch.tensor([.5, .99], device=dev)).tolist()} {rc.max().item():.3f}")
    bs = torch.full((N, K), -9.0, device=dev); bi = torch.full((N, K), -1, dtype=torch.long, device=dev)
    bc = torch.zeros((N, K), device=dev)
    for s in range(0, len(keep), batch):
        cos = (new @ cvec(s).T).float()
        sc = 2 * cos - rx[:, None] - rc[None, s:s + cos.shape[1]]
        v, ix = sc.topk(K, dim=1)
        allv = torch.cat([bs, v], 1); alli = torch.cat([bi, ix + s], 1); allc = torch.cat([bc, cos.gather(1, ix)], 1)
        o = allv.topk(K, dim=1).indices
        bs, bi, bc = allv.gather(1, o), alli.gather(1, o), allc.gather(1, o)
    bs, bi, bc = bs.cpu().numpy(), bi.cpu().numpy(), bc.cpu().numpy()
    order = np.argsort(-bs, axis=None)
    taken, out = set(), {}
    for flat in order:
        r, k = divmod(int(flat), K)
        if new_start + r in out or bi[r, k] < 0:
            continue
        st = keep[bi[r, k]][0]
        if st in taken:
            continue
        taken.add(st); out[new_start + r] = (st, round(float(bc[r, k]), 4), round(float(bs[r, k]), 4))
    for r in range(N):
        out.setdefault(new_start + r, ("", round(float(bc[r, 0]), 4), round(float(bs[r, 0]), 4)))
    log(f"v2 assigned {sum(1 for v in out.values() if v[0])}/{N} rows to distinct strings")
    return out


def filter_map(m, min_cos):
    return {i: (v if v[1] >= min_cos else ("",) + tuple(v[1:])) for i, v in m.items()}


def build_candidates_freq(texts, extra_tokens=(), max_sub=12):
    """like build_candidates, but also returns how often each candidate occurs in the corpus (used to break ties)"""
    words = {}
    for s in texts:
        s = unicodedata.normalize("NFC", s)
        for w in s.split():
            words[w] = words.get(w, 0) + 1
            w2 = "".join(ch for ch in w if not unicodedata.category(ch).startswith("P"))
            if w2 and w2 != w:
                words[w2] = words.get(w2, 0) + 1
    freq = {t: 1 for t in extra_tokens}
    for w, n in words.items():
        L = len(w)
        for a in range(L):
            for b in range(a + 1, min(L, a + max_sub) + 1):
                sub = w[a:b]
                freq[sub] = freq.get(sub, 0) + n
                if a == 0:
                    freq[" " + sub] = freq.get(" " + sub, 0) + n
    cands = [c for c in freq if c.strip()]
    return cands, len(words), freq


def dedupe_anagrams(cands, base_tok, freq):
    """mean-of-pieces embeddings ignore piece order, so candidates made of the same base pieces in a different order
    tie exactly.  Keep only the most frequent one per piece-multiset."""
    enc = base_tok(cands, add_special_tokens=False).input_ids
    best = {}
    for c, ids in zip(cands, enc):
        k = tuple(sorted(ids))
        if k not in best or freq.get(c, 0) > freq.get(best[k], 0):
            best[k] = c
    return list(best.values())
