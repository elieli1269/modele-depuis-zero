#!/usr/bin/env python3
"""Petit modèle de langage entraîné DEPUIS ZÉRO (aucun poids pré-entraîné).
Transformer décodeur écrit à la main (PyTorch), tokenizer BPE entraîné sur le corpus.
Corpus : livres français du domaine public via Project Gutenberg (API Gutendex).
"""
import json, math, os, random, re, time, urllib.request, urllib.error
import torch, torch.nn as nn, torch.nn.functional as F

SEED = 42
random.seed(SEED); torch.manual_seed(SEED)
OUT = os.environ.get("OUT_DIR", ".")
TRAIN_MINUTES = float(os.environ.get("TRAIN_MINUTES", "40"))
BLOCK, BATCH = 384, 48
N_LAYER, N_HEAD, N_EMBD = 8, 8, 512
VOCAB_SIZE = 8000
LR = 3e-4

# ---------- corpus ----------
def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "modele-depuis-zero/1.0 (recherche)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def get_corpus(max_books=50, max_chars=25_000_000):
    texts, books = [], []
    url = "https://gutendex.com/books/?languages=fr&sort=popular"
    while url and len(books) < max_books and sum(len(t) for t in texts) < max_chars:
        for attempt in range(3):
            try:
                data = json.loads(fetch(url, timeout=300)); break
            except Exception as e:
                print("gutendex retry", attempt, e, flush=True)
                if attempt == 2: raise
        for b in data["results"]:
            if len(books) >= max_books: break
            fmts = b.get("formats", {})
            txt_url = None
            for k, v in fmts.items():
                if k.startswith("text/plain") and "utf-8" in k:
                    txt_url = v; break
            if not txt_url:
                for k, v in fmts.items():
                    if k.startswith("text/plain"):
                        txt_url = v; break
            if not txt_url: continue
            txt_url = f"https://www.gutenberg.org/cache/epub/{b['id']}/pg{b['id']}.txt"
            try:
                raw = fetch(txt_url, timeout=120)
            except Exception as e:
                print("skip", b["id"], e, flush=True); continue
            try:
                t = raw.decode("utf-8")
            except UnicodeDecodeError:
                t = raw.decode("latin-1", errors="ignore")
            # retirer en-tête/pied Gutenberg
            m = re.search(r"\*\*\* START OF.*?\*\*\*", t, re.S)
            if m: t = t[m.end():]
            m = re.search(r"\*\*\* END OF", t)
            if m: t = t[:m.start()]
            t = t.replace("\r\n", "\n")
            t = re.sub(r"\n{3,}", "\n\n", t).strip()
            if len(t) < 20000: continue
            texts.append(t)
            books.append({"id": b["id"], "title": b["title"],
                          "authors": [a["name"] for a in b.get("authors", [])],
                          "chars": len(t)})
            print(f"livre {len(books)}: {b['title'][:60]} ({len(t)} car.)", flush=True)
        url = data.get("next")
    return "\n\n".join(texts), books

# ---------- tokenizer BPE (byte-level, entraîné ici avec la lib tokenizers) ----------
class Tokenizer:
    def __init__(self, tk):
        self.tk = tk
    def encode(self, text):
        return self.tk.encode(text).ids
    def decode(self, ids):
        return self.tk.decode(ids)
    def save(self, path):
        self.tk.save(path)
    @staticmethod
    def load(path):
        from tokenizers import Tokenizer as TK
        return Tokenizer(TK.from_file(path))
    def __len__(self):
        return self.tk.get_vocab_size()

def train_bpe(text, vocab_size):
    from tokenizers import Tokenizer as TK, models, trainers, pre_tokenizers, decoders
    tk = TK(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator([text[i:i+1000000] for i in range(0, len(text), 1000000)], trainer)
    return Tokenizer(tk)

# ---------- modèle ----------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.attn = nn.MultiheadAttention(N_EMBD, N_HEAD, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4*N_EMBD), nn.GELU(),
                                 nn.Linear(4*N_EMBD, N_EMBD), nn.Dropout(0.1))
    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, idx, targets=None):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device)))
        for b in self.blocks: x = b(x)
        logits = self.head(self.ln(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, n, temp=0.8, top_k=40):
        for _ in range(n):
            logits, _ = self(idx[:, -BLOCK:])
            logits = logits[:, -1] / temp
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
        return idx

def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)
    if os.path.exists("/content/corpus.txt") and os.path.exists("/content/books.json"):
        text = open("/content/corpus.txt", encoding="utf-8").read()
        books = json.load(open("/content/books.json"))
        print("corpus depuis cache", flush=True)
    else:
        text, books = get_corpus()
        open("/content/corpus.txt", "w", encoding="utf-8").write(text)
        json.dump(books, open("/content/books.json", "w"), ensure_ascii=False)
    print(f"corpus: {len(books)} livres, {len(text)} caractères", flush=True)
    split = int(len(text) * 0.98)
    train_text, val_text = text[:split], text[split:]
    tok = train_bpe(train_text, VOCAB_SIZE)
    vocab = tok
    print("vocab final", len(tok), flush=True)
    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
    print(f"tokens train {len(train_ids)} val {len(val_ids)}", flush=True)

    model = GPT(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"paramètres: {n_params/1e6:.1f}M", flush=True)

    def sample(model, prompt, n=120):
        model.eval()
        ids = torch.tensor([tok.encode(prompt)], device=device)
        out = model.generate(ids, n)
        model.train()
        return tok.decode(out[0].tolist())

    prompts = ["Le matin, ", "Il était une fois ", "Paris est "]
    before = [sample(model, p) for p in prompts]
    print("AVANT:", before[0][:200], flush=True)

    def get_batch(data):
        ix = torch.randint(len(data) - BLOCK - 1, (BATCH,))
        x = torch.stack([data[i:i+BLOCK] for i in ix])
        y = torch.stack([data[i+1:i+BLOCK+1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def val_loss(model, batches=40):
        model.eval(); tot = 0
        for _ in range(batches):
            x, y = get_batch(val_ids)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                _, l = model(x, y)
            tot += l.item()
        model.train()
        return tot / batches

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    deadline = time.time() + TRAIN_MINUTES * 60
    step, tokens_seen, losses = 0, 0, []
    model.train()
    while time.time() < deadline:
        # lr cosine vers 10%
        frac = 1 - (deadline - time.time()) / (TRAIN_MINUTES * 60)
        lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups: g["lr"] = lr
        x, y = get_batch(train_ids)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        step += 1; tokens_seen += BATCH * BLOCK
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"step {step} loss {sum(losses[-100:])/len(losses[-100:]):.3f} "
                  f"tokens {tokens_seen/1e6:.1f}M temps {time.time()-t0:.0f}s", flush=True)
    vl = val_loss(model)
    after = [sample(model, p) for p in prompts]
    print("APRÈS:", after[0], flush=True)
    print(f"val loss {vl:.3f} perplexité {math.exp(vl):.1f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"vocab_size": len(vocab), "block": BLOCK,
                           "n_layer": N_LAYER, "n_head": N_HEAD, "n_embd": N_EMBD}},
               os.path.join(OUT, "modele.pt"))
    tok.save(os.path.join(OUT, "tokenizer.json"))
    results = {
        "depuis_zero": True, "aucun_poids_preentraine": True,
        "parametres": n_params, "contexte": BLOCK, "vocab": len(vocab),
        "corpus": {"source": "Project Gutenberg via Gutendex, livres français domaine public",
                   "livres": books, "caracteres": len(text),
                   "tokens_train": int(len(train_ids)), "tokens_val": int(len(val_ids))},
        "entrainement": {"steps": step, "tokens_vus": tokens_seen,
                         "minutes": TRAIN_MINUTES, "device": device,
                         "loss_debut": sum(losses[:20])/max(len(losses[:20]),1),
                         "loss_fin": sum(losses[-100:])/max(len(losses[-100:]),1),
                         "val_loss": vl, "perplexite_val": math.exp(vl)},
        "echantillons_avant": before, "echantillons_apres": after,
        "prompts": prompts, "seed": SEED,
    }
    with open(os.path.join(OUT, "resultats.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("TERMINÉ", flush=True)

if __name__ == "__main__":
    main()
