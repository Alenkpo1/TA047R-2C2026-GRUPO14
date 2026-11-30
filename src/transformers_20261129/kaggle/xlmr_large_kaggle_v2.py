"""XLM-RoBERTa large en Kaggle (2 x T4). Grupo 14, TP2.

Uso: python xlmr_large_kaggle.py dev|final  (cada uno en una GPU distinta)
  dev   -> ajusta con folds 1,2 de desarrollo (27.192), evalúa en fold 0 (13.618)
           y guarda p_dev_epK, p_hold_epK, p_test_dev_epK por época.
  final -> ajusta con las 51.000 filas y guarda p_test_epK por época + pesos fp16.
La partición es la del grupo (particiones.csv, sha 8f9580dd...), embebida como codigos.npy.
Checkpoint sin supervisión de sentimiento: FacebookAI/xlm-roberta-large.
"""
import glob, json, math, os, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODE = sys.argv[1]
SEED = int(os.environ.get("SEED", "20261128")); EPOCHS = int(os.environ.get("EPOCHS", "3")); TAG = os.environ.get("TAG", "")
MODEL_ID, REVISION = "FacebookAI/xlm-roberta-large", None
CFG = dict(max_tokens=128, lr=1e-5, epochs=EPOCHS, batch_limit=16, token_budget=2048, accum=2,
           warmup=0.1, weight_decay=0.01, class_weights=[1.0, 1.42, 1.0], seed=SEED, freeze_emb=True)
OUT = Path("/kaggle/working") / (MODE + TAG)
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def f1(y, p):
    m = np.bincount(3 * y + p, minlength=9).reshape(3, 3); d = m.sum(0) + m.sum(1)
    return float(np.divide(2 * m.diagonal(), d, out=np.zeros(3), where=d != 0).mean())


def batches(idx, L, shuffle=False, seed=1, limit=None, budget=None):
    limit, budget = limit or CFG["batch_limit"], budget or CFG["token_budget"]
    rng = np.random.default_rng(seed); idx = np.asarray(idx)
    if shuffle: idx = rng.permutation(idx)
    blocks = np.array_split(idx, max(1, math.ceil(len(idx) / 1024))) if shuffle else [idx]
    out = []
    for b in blocks:
        cur = []
        for i in b[np.argsort(L[b], kind="stable")]:
            if cur and (len(cur) == limit or (len(cur) + 1) * L[i] > budget):
                out.append(cur); cur = []
            cur.append(int(i))
        if cur: out.append(cur)
    if shuffle: rng.shuffle(out)
    return out


def collate(ids, b, pad):
    n = max(len(ids[i]) for i in b)
    t = np.full((len(b), n), pad, np.int64); a = np.zeros((len(b), n), np.int64)
    for j, i in enumerate(b):
        t[j, :len(ids[i])] = ids[i]; a[j, :len(ids[i])] = 1
    return torch.as_tensor(t, device=dev), torch.as_tensor(a, device=dev)


def predict(model, idx, ids, L, pad):
    model.eval(); res = np.empty((len(L), 3), np.float32)
    with torch.inference_mode():
        for b in batches(idx, L, limit=64, budget=8192):
            t, a = collate(ids, b, pad)
            with torch.autocast("cuda", torch.float16):
                res[b] = model(input_ids=t, attention_mask=a).logits.float().softmax(1).cpu().numpy()
    model.train(); return res[idx]


def main():
    seed_all(CFG["seed"])
    tr = pd.read_csv(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
    te = pd.read_csv(glob.glob("/kaggle/input/**/test.csv", recursive=True)[0])
    assert tr.id.equals(pd.Series(np.arange(len(tr)))) and len(tr) == 51000 and len(te) == 8500
    code = np.load("/kaggle/working/codigos.npy")   # 0,1,2 = fold de desarrollo; 3 = seguimiento
    assert len(code) == len(tr)
    fit = np.flatnonzero((code == 1) | (code == 2)); val = np.flatnonzero(code == 0); hold = np.flatnonzero(code == 3)
    assert (len(fit), len(val), len(hold)) == (27192, 13618, 10190), (len(fit), len(val), len(hold))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    texts = tr.text.tolist() + te.text.tolist()
    ids = tok(texts, max_length=CFG["max_tokens"], truncation=True)["input_ids"]
    L = np.array([len(x) for x in ids]); pad = tok.pad_token_id
    y = np.r_[tr.label.values.astype(np.int64), np.zeros(len(te), np.int64)]
    test_idx = np.arange(len(tr), len(tr) + len(te))
    train_idx = fit if MODE == "dev" else np.arange(len(tr))
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=3).to(dev)
    if CFG["freeze_emb"]:
        model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    nd = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in nd)], "weight_decay": CFG["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in nd)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=CFG["lr"])
    scaler = torch.amp.GradScaler("cuda")
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(CFG["class_weights"], device=dev))
    per = len(batches(train_idx, L, True, CFG["seed"] + 1))
    total = math.ceil(per * CFG["epochs"] / CFG["accum"]); warm = max(1, int(CFG["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    hist = []
    for ep in range(1, CFG["epochs"] + 1):
        t0 = time.time(); run = 0.0; gs = batches(train_idx, L, True, CFG["seed"] + ep)
        opt.zero_grad(set_to_none=True)
        for b, g in enumerate(gs):
            t, a = collate(ids, g, pad)
            with torch.autocast("cuda", torch.float16):
                logits = model(input_ids=t, attention_mask=a).logits
            loss = lossf(logits.float(), torch.as_tensor(y[g], device=dev))
            scaler.scale(loss / CFG["accum"]).backward()
            if (b + 1) % CFG["accum"] == 0 or b + 1 == len(gs):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            run += loss.item()
            if (b + 1) % 400 == 0:
                el = time.time() - t0
                print(f"{MODE} ep{ep} {b+1}/{len(gs)} loss {run/(b+1):.4f} ~{el/(b+1)*len(gs)/60:.1f} min/ep "
                      f"VRAM {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
        rec = {"epoch": ep, "loss": run / len(gs), "seconds": time.time() - t0}
        if MODE == "dev":
            pd_ = predict(model, val, ids, L, pad); rec["f1_dev"] = f1(y[val], pd_.argmax(1))
            np.save(OUT / f"p_dev_ep{ep}.npy", pd_)
            np.save(OUT / f"p_hold_ep{ep}.npy", predict(model, hold, ids, L, pad))
            np.save(OUT / f"p_test_dev_ep{ep}.npy", predict(model, test_idx, ids, L, pad))
        else:
            np.save(OUT / f"p_test_ep{ep}.npy", predict(model, test_idx, ids, L, pad))
        hist.append(rec); print(MODE, rec, flush=True)
        (OUT / "historia.json").write_text(json.dumps({"model": MODEL_ID, "config": CFG, "history": hist}, indent=2))
        if MODE == "dev" and rec["f1_dev"] < 0.45:
            print("Colapso (predice una sola clase); se corta.", flush=True); break
    if MODE == "final":
        torch.save({k: v.half() for k, v in model.state_dict().items()}, OUT / "xlmr_large_final_fp16.pt")
    print("FIN", MODE, flush=True)


if __name__ == "__main__":
    main()
