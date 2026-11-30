"""Ajuste completo (todas las capas) de un encoder en español para las reseñas.

Por defecto BETO cased (dccuchile/bert-base-spanish-wwm-cased), sin supervisión
externa: solo preentrenamiento sin etiquetas + nuestras etiquetas de train.

Etapas:
  dev   -> ajusta con fold!=0 de desarrollo (27.192), elige época en fold 0
           (13.618), guarda p_dev.npy, p_hold.npy y p_test_dev.npy.
  final -> reentrena con las 51.000 filas durante la mejor época y guarda p_test.npy.

Ejemplo (desde la raíz del repositorio):
  python src/transformers_20261129/beto_full.py --stage dev
  python src/transformers_20261129/beto_full.py --stage final
Si se queda sin memoria: agregar --grad_ckpt, después --token_budget 512.
"""
import argparse, hashlib, json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DEFAULT = Path(__file__).resolve().parents[2]  # raíz del repositorio


def digest(path):
    with open(path, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def f1_macro(y, pred):
    m = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    d = m.sum(0) + m.sum(1)
    return float(np.divide(2 * m.diagonal(), d, out=np.zeros(3), where=d != 0).mean())


def batches(indices, lengths, limit, budget, shuffle=False, seed=1):
    """Lotes por longitud: como máximo `limit` textos y `budget` tokens con padding."""
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices)
    if shuffle:
        indices = rng.permutation(indices)
    blocks = np.array_split(indices, max(1, math.ceil(len(indices) / 1024))) if shuffle else [indices]
    groups = []
    for block in blocks:
        ordered = block[np.argsort(lengths[block], kind="stable")]
        cur = []
        for i in ordered:
            if cur and (len(cur) == limit or (len(cur) + 1) * lengths[i] > budget):
                groups.append(cur); cur = []
            cur.append(int(i))
        if cur:
            groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(ids, idx, pad_id, device):
    n = max(len(ids[i]) for i in idx)
    tok = np.full((len(idx), n), pad_id, dtype=np.int64)
    att = np.zeros((len(idx), n), dtype=np.int64)
    for j, i in enumerate(idx):
        tok[j, :len(ids[i])] = ids[i]; att[j, :len(ids[i])] = 1
    return torch.as_tensor(tok, device=device), torch.as_tensor(att, device=device)


def new_model(path, args):
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=3, id2label={0: "NEG", 1: "NEU", 2: "POS"},
        label2id={"NEG": 0, "NEU": 1, "POS": 2}, attn_implementation="sdpa")
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    if args.freeze_emb:
        model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    return model.to(args.device)


def predict(model, idx, ids, lengths, pad_id, args):
    model.eval()
    out = np.empty((len(lengths), 3), dtype=np.float32)
    with torch.inference_mode():
        for b in batches(idx, lengths, 64, 8192):
            t, a = collate(ids, b, pad_id, args.device)
            with torch.autocast("cuda", torch.float16, enabled=args.device == "cuda"):
                logits = model(input_ids=t, attention_mask=a).logits
            out[b] = logits.float().softmax(1).cpu().numpy()
    return out[idx]


def train(args, path, idx, y, ids, lengths, pad_id, epochs, tag, val=None, extra=None):
    seed_everything(args.seed)
    model = new_model(path, args)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "LayerNorm.bias")
    params = [p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in no_decay)]
    params_nd = [p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in no_decay)]
    opt = torch.optim.AdamW([{"params": params, "weight_decay": args.weight_decay},
                             {"params": params_nd, "weight_decay": 0.0}], lr=args.lr, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(args.class_weights, device=args.device))
    per_epoch = len(batches(idx, lengths, args.batch_limit, args.token_budget, True, args.seed + 1))
    total_updates = math.ceil(per_epoch * epochs / args.accum)
    warm = max(1, int(args.warmup * total_updates))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total_updates - s) / max(1, total_updates - warm)) if s >= warm else (s + 1) / warm)
    history, best, best_ep = [], -1.0, 0
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter(); model.train(); running = 0.0
        groups = batches(idx, lengths, args.batch_limit, args.token_budget, True, args.seed + ep)
        opt.zero_grad(set_to_none=True)
        for b, g in enumerate(groups):
            t, a = collate(ids, g, pad_id, args.device)
            target = torch.as_tensor(y[g], device=args.device)
            with torch.autocast("cuda", torch.float16, enabled=args.device == "cuda"):
                logits = model(input_ids=t, attention_mask=a).logits
            loss = loss_fn(logits.float(), target)
            scaler.scale(loss / args.accum).backward()
            if (b + 1) % args.accum == 0 or b + 1 == len(groups):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            running += loss.item()
            if (b + 1) % 300 == 0:
                el = time.perf_counter() - t0
                print(f"{tag} ep{ep} {b+1}/{len(groups)} loss {running/(b+1):.4f} "
                      f"{el:.0f}s (~{el/(b+1)*len(groups)/60:.1f} min/época) "
                      f"VRAM max {torch.cuda.max_memory_allocated()/2**30:.2f} GB" if args.device == "cuda" else "", flush=True)
        rec = {"epoch": ep, "loss": running / len(groups), "seconds": time.perf_counter() - t0}
        save = ep == epochs
        if val is not None:
            p = predict(model, val, ids, lengths, pad_id, args)
            rec["f1_macro"] = f1_macro(y[val], p.argmax(1))
            np.save(args.run / f"p_dev_ep{ep}.npy", p)
            save = rec["f1_macro"] > best
            if save:
                best = rec["f1_macro"]; np.save(args.run / "p_dev.npy", p)
        if save:
            best_ep = ep
            name = "best_dev.pt" if tag == "desarrollo" else "final.pt"
            torch.save(model.state_dict(), args.run / (name + ".partial"))
            (args.run / (name + ".partial")).replace(args.run / name)
            if extra is not None:   # predicciones del mejor checkpoint sin recargar
                for fname, ix in extra.items():
                    np.save(args.run / fname, predict(model, ix, ids, lengths, pad_id, args))
        history.append(rec)
        write_json(args.run / f"{tag}_historia.json", history)
        print(tag, rec, flush=True)
        if val is not None and ep == 2 and best < args.abort_below:
            print(f"CORTE: mejor F1 dev {best:.4f} < {args.abort_below} tras 2 épocas. Idea descartada.", flush=True)
            break
    del model, opt; torch.cuda.empty_cache()
    return best_ep, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "final"], required=True)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--run", type=Path, default=ROOT_DEFAULT / "resultados" / "beto_20261129")
    ap.add_argument("--model_id", default="dccuchile/bert-base-spanish-wwm-cased")
    ap.add_argument("--revision", default=None, help="commit fijo; si falta se usa el último")
    ap.add_argument("--pretrained", type=Path, default=ROOT_DEFAULT / "modelos" / "beto_20261129" / "preentrenado")
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_limit", type=int, default=16)
    ap.add_argument("--token_budget", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--class_weights", type=float, nargs=3, default=[1.0, 1.42, 1.0])
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--abort_below", type=float, default=0.700)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--freeze_emb", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.model_id != "dccuchile/bert-base-spanish-wwm-cased" and args.run.name == "beto_20261129":
        slug = {"xlm-roberta-base": "xlmr_base"}.get(args.model_id.split("/")[-1], args.model_id.split("/")[-1])
        args.run = ROOT_DEFAULT / "resultados" / f"{slug}_20261129"
        args.pretrained = ROOT_DEFAULT / "modelos" / f"{slug}_20261129" / "preentrenado"
    args.run.mkdir(parents=True, exist_ok=True)
    if args.device != "cuda":
        print("ATENCIÓN: no hay CUDA; en CPU esto tarda horas.", flush=True)

    # 1. Checkpoint local con revisión fijada
    meta_path = args.pretrained / "procedencia.json"
    if not meta_path.exists():
        from huggingface_hub import model_info, snapshot_download
        sha = args.revision or model_info(args.model_id).sha
        from huggingface_hub import list_repo_files
        ignore = ["*.msgpack", "*.h5", "tf_*", "flax_*", "*.ckpt*", "*.onnx", "onnx/*"]
        if "model.safetensors" in list_repo_files(args.model_id, revision=sha):
            ignore.append("*.bin")
        snapshot_download(args.model_id, revision=sha, local_dir=args.pretrained, ignore_patterns=ignore)
        write_json(meta_path, {"model_id": args.model_id, "revision": sha,
                               "url": f"https://huggingface.co/{args.model_id}/tree/{sha}",
                               "supervision": "solo preentrenamiento sin etiquetas (sin ajuste de sentimiento)"})
    prov = json.loads(meta_path.read_text(encoding="utf-8"))
    print("Checkpoint:", prov, flush=True)

    tok = AutoTokenizer.from_pretrained(args.pretrained, **({"do_lower_case": False} if "cased" in args.model_id and "uncased" not in args.model_id else {}))
    probe = tok.tokenize("Hola Amazon")
    print("Prueba tokenizer:", probe, flush=True)
    if "cased" in args.model_id and "uncased" not in args.model_id:
        assert any(ch.isupper() for t in probe for ch in t), "El tokenizer está pasando a minúsculas un modelo cased"
    pad_id = tok.pad_token_id

    # 2. Datos y partición (idéntica al experimento de RoBERTuito)
    train_p, test_p, parts_p = args.root / "datos/train.csv", args.root / "datos/test.csv", args.root / "resultados/particiones.csv"
    df, test, parts = pd.read_csv(train_p), pd.read_csv(test_p), pd.read_csv(parts_p)
    assert df.id.equals(parts.id) and df.label.equals(parts.label)
    assert digest(parts_p) == "8f9580dd09c5788d44268911255aefc6868765d15ee3863363e92f82e5d607e1", "particiones.csv cambió"
    fit = np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.ne(0))
    val = np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.eq(0))
    hold = np.flatnonzero(parts.partition.eq("test_local"))
    test_idx = np.arange(len(df), len(df) + len(test))
    texts = df.text.tolist() + test.text.tolist()
    ids = tok(texts, max_length=args.max_tokens, truncation=True, padding=False)["input_ids"]
    lengths = np.array([len(x) for x in ids], dtype=np.int64)
    print(f"Truncados a {args.max_tokens}: train {np.mean(lengths[:len(df)]>=args.max_tokens):.2%} "
          f"test {np.mean(lengths[len(df):]>=args.max_tokens):.2%}", flush=True)
    y = np.r_[df.label.to_numpy(np.int64), np.zeros(len(test), np.int64)]
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    if args.stage == "dev":
        ep, hist = train(args, args.pretrained, fit, y, ids, lengths, pad_id, args.epochs, "desarrollo", val,
                         extra={"p_hold.npy": hold, "p_test_dev.npy": test_idx})
        p_dev = np.load(args.run / "p_dev.npy")
        write_json(args.run / "training.json", dict(
            checkpoint=prov, config=cfg, history=hist, best_epoch=ep, best_dev_f1=f1_macro(y[val], p_dev.argmax(1)),
            fit_rows=len(fit), dev_rows=len(val), hold_rows=len(hold),
            hold_f1_solo=f1_macro(y[hold], np.load(args.run / "p_hold.npy").argmax(1)),
            control={"robertuito_solo_dev": 0.7072185677646772, "robertuito_solo_hold": 0.7191901165202129,
                     "mezcla_actual_hold": 0.7261016489059484},
            partition_sha256=digest(parts_p), train_sha256=digest(train_p), test_sha256=digest(test_p)))
        print("Listo. Ahora corré mezclar_beto.py para decidir.", flush=True)
    else:
        info = json.loads((args.run / "training.json").read_text(encoding="utf-8"))
        ep = int(info["best_epoch"])
        print(f"Reentreno final con {len(df)} filas durante {ep} épocas", flush=True)
        _, hist = train(args, args.pretrained, np.arange(len(df)), y, ids, lengths, pad_id, ep, "final",
                        extra={"p_test.npy": test_idx})
        info["final"] = {"epochs": ep, "rows": len(df), "history": hist}
        write_json(args.run / "training.json", info)
        print("Predicción final de test lista: p_test.npy", flush=True)


if __name__ == "__main__":
    main()
