"""Predice desde los pesos entrenados y los textos originales, sin matrices guardadas."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from experiment import CFG, WEIGHT_SHA, Top, attention, batches, digest, new_model
from nov28_selection import combine, load_logit, normalized


def robertuito(texts, pretrained, checkpoint, device):
    if digest(pretrained / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("El checkpoint de origen difiere de la revisión entrenada.")
    tokenizer = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    ids = tokenizer(list(texts), truncation=True, max_length=CFG["max_tokens"],
                    padding=False, return_attention_mask=False)["input_ids"]
    lengths = np.array([len(tokens) for tokens in ids])
    base = new_model(pretrained).eval().to(device)
    top = Top(base).to(device).eval()
    top.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    probs = np.empty((len(ids), 3), dtype=np.float64)
    with torch.inference_mode():
        for batch in batches(range(len(ids)), lengths):
            tokens = np.full((len(batch), int(max(lengths[batch]))), 1, dtype=np.int64)
            for row, idx in enumerate(batch):
                tokens[row, :lengths[idx]] = ids[idx]
            x = torch.as_tensor(tokens, device=device)
            mask = x.ne(1)
            with torch.autocast(device, torch.float16, enabled=device=="cuda"):
                hidden = base.roberta.embeddings(input_ids=x)
                attn = attention(mask, hidden.dtype)
                for layer in base.roberta.encoder.layer[:CFG["frozen_layers"]]:
                    hidden = layer(hidden, attention_mask=attn)[0]
            logits = top(hidden.half().float(), mask)
            probs[batch] = logits.float().softmax(1).cpu().numpy()
    return probs


def predict(texts, historical, package, device):
    sys.path.insert(0, str(historical / "src"))
    from transformer_sentimiento import predict_bundle as predict_albert
    from red_neuronal_texto import predict_bundle as predict_gru

    summary = json.loads((package/"resultados/robertuito_20261128/seleccion.json").read_text(encoding="utf-8"))
    weights = summary["weights"]
    probabilities = []
    selected_weights = []
    for source in summary["model_order"]:
        if weights[source] == 0:
            continue
        if source == "nuevo":
            p = robertuito(texts, package/"modelos/robertuito_20261128/preentrenado", package/"modelos/robertuito_20261128/final.pt", device)
        elif source == "ALBERT":
            _, p = predict_albert(historical/"modelos/transformer_base_20261115/ALBERT_final.joblib",
                                  texts, device="cpu", batch_size=24)
        elif source == "GRU":
            _, p = predict_gru(historical/"modelos/RedNeuronal_final.joblib", texts)
        elif source == "logistica":
            vectorizer, estimator = load_logit(historical, "final")
            p = estimator.predict_proba(vectorizer.transform(texts))
        else:
            raise ValueError(f"Componente desconocido {source}")
        probabilities.append(normalized(p, len(texts)))
        selected_weights.append(weights[source])
        if device == "cuda":
            torch.cuda.empty_cache()
    return combine(probabilities, selected_weights, summary["neutral_multiplier"])


def main():
    package = Path(__file__).resolve().parents[2]  # raíz del repo
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=package)
    parser.add_argument("--test", type=Path, help="CSV con id y text")
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda","cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    test_path = args.test or args.root/"datos/test.csv"
    df = pd.read_csv(test_path)
    if df.empty or not df.id.is_unique or df[["id","text"]].isna().any().any():
        raise ValueError("Se requieren IDs únicos y textos completos.")
    result = pd.DataFrame({"id":df.id, "label":predict(df.text,args.root,package,args.device).argmax(axis=1)})
    if args.test is None:
        ids = pd.read_csv(args.root/"datos/sample_submission.csv").id
        result = result.set_index("id").loc[ids].reset_index()
    result.to_csv(args.salida, index=False)
    print(f"{len(result)} predicciones en {args.salida}")


if __name__ == "__main__":
    main()
