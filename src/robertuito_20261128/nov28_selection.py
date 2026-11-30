"""Selección de la submission del 28/11 usando exclusivamente el fold 0 de desarrollo.

Invocar después del entrenamiento, tras liberar los modelos de GPU. Requiere
las dependencias del TP2 y la carpeta de la entrega histórica. p_dev contiene
el fold 0, p_hold el holdout histórico y p_test el test de Kaggle, siempre en
el orden original de train.csv/test.csv, columnas [negativa, neutra, positiva].
Las primeras dos matrices deben provenir de modelos que no se entrenaron con
las respectivas filas. La tercera debe provenir del modelo final.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold


NAMES = ("nuevo", "ALBERT", "GRU", "logistica")
MULTIPLIERS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
HISTORY = Path("resultados/transformer_base_20261115")
PROB_COLUMNS = ["p0", "p1", "p2"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(matrix, length):
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape != (length, 3) or not np.isfinite(a).all():
        raise ValueError(f"Se esperaban {length} filas y 3 probabilidades finitas por fila")
    if a.min() < -2e-6 or not np.allclose(a.sum(axis=1), 1, atol=3e-5, rtol=0):
        raise ValueError("Las entradas deben ser probabilidades en orden de clases 0,1,2")
    a = np.maximum(a, 0.0)
    return a / a.sum(axis=1, keepdims=True)


def adjust(matrix, multiplier):
    p = matrix * np.array([1.0, multiplier, 1.0])
    return p / p.sum(axis=1, keepdims=True)


def combine(components, weights, multiplier):
    mixed = sum(w * a for w, a in zip(weights, components))
    return adjust(mixed, multiplier)


def candidates():
    # La nueva base representa entre 50 y 90%. Se incluyen alternativas con
    # y sin ALBERT. La contribución mínima de una base activa es del 5%.
    for new_units in (10, 13, 15, 16, 17, 18):
        residual = 20 - new_units
        for albert_units, gru_units in itertools.product(range(residual + 1), repeat=2):
            logit_units = residual - albert_units - gru_units
            if logit_units < 0:
                continue
            units = (new_units, albert_units, gru_units, logit_units)
            if sum(w > 0 for w in units) >= 3:
                yield [w / 20.0 for w in units]


def f1(y, prediction):
    matrix = np.bincount(3 * y + prediction, minlength=9).reshape(3, 3)
    denominator = matrix.sum(axis=1) + matrix.sum(axis=0)
    return float(np.divide(2 * matrix.diagonal(), denominator,
                           out=np.zeros(3), where=denominator != 0).mean())


def ranked(rows, criterion):
    return max(rows, key=lambda row: (row[criterion], min(row["halves"]),
                                      -abs(row["neutral_multiplier"] - 1),
                                      row["weights"][0]))


def tune(components, y, half):
    rows = []
    for weights in candidates():
        mixed = sum(w * a for w, a in zip(weights, components))
        for neutral in MULTIPLIERS:
            pred = (mixed * [1, neutral, 1]).argmax(axis=1)
            scores = [f1(y[half == i], pred[half == i]) for i in (0, 1)]
            rows.append(dict(weights=weights, neutral_multiplier=neutral,
                             halves=scores, half0=scores[0], half1=scores[1],
                             mean_half_f1=float(np.mean(scores)), pooled_f1=f1(y, pred)))
    best = ranked(rows, "mean_half_f1")
    # El desempate de cada mitad usa sólo parámetros, nunca la otra mitad.
    cross = []
    for i in (0, 1):
        winner = max(rows, key=lambda row: (row[f"half{i}"],
                     -abs(row["neutral_multiplier"] - 1), row["weights"][0]))
        cross.append(dict(selected_in=i, assessed_in=1-i, weights=winner["weights"],
                          neutral_multiplier=winner["neutral_multiplier"],
                          f1=winner[f"half{1-i}"]))
    return best, rows, cross


def metrics(y, p):
    pred = p.argmax(axis=1)
    return dict(f1_macro=float(f1_score(y, pred, average="macro", labels=[0,1,2])),
                accuracy=float(accuracy_score(y, pred)),
                confusion_matrix=confusion_matrix(y, pred, labels=[0,1,2]).tolist(),
                class_report=classification_report(y, pred, labels=[0,1,2],
                                                    output_dict=True, zero_division=0))


def load_logit(root, suffix):
    path = root / f"modelos/mejora_20261115/EnsambleLineal_{suffix}.joblib"
    pack = joblib.load(path)
    comp = next(c for c in pack["components"] if c["family"] == "logit")
    if comp["C"] != 2 or comp["model"].classes_.tolist() != [0,1,2]:
        raise ValueError("La base logística histórica no coincide con la selección de desarrollo")
    return pack["vectorizers"][comp["kind"]], comp["model"]


def input_frames(root):
    train = pd.read_csv(root / "datos/train.csv")
    test = pd.read_csv(root / "datos/test.csv")
    parts = pd.read_csv(root / "resultados/particiones.csv")
    if not train.id.equals(parts.id) or not train.label.equals(parts.label):
        raise ValueError("El orden de particiones.csv difiere de train.csv")
    dev_mask = parts.partition.eq("desarrollo")
    fold0 = parts.loc[dev_mask, "cv_fold"].eq(0).to_numpy()
    dev = train.loc[dev_mask & parts.cv_fold.eq(0)].reset_index(drop=True)
    hold = train.loc[parts.partition.eq("test_local")].reset_index(drop=True)
    return dev, hold, test, fold0


FINAL_REFERENCES = ["datos/test.csv", "modelos/transformer_base_20261115/ALBERT_final.joblib",
                    "modelos/RedNeuronal_final.joblib",
                    "modelos/mejora_20261115/EnsambleLineal_final.joblib",
                    "submissions/submission_mejora_albert_base.csv"]


def precompute_test(root, run):
    """Cache CPU (3 hilos) de componentes históricos, sin usar GPU ni ajustar modelos."""
    root, run = Path(root).resolve(), Path(run).resolve()
    run.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0,str(root/"src"))
    from transformer_sentimiento import predict_bundle as predict_albert
    from red_neuronal_texto import configure_cpu, predict_bundle as predict_gru
    configure_cpu(3)
    test=pd.read_csv(root/"datos/test.csv")
    path=run/"referencias_test.npz"
    checks={key:sha256(root/key) for key in FINAL_REFERENCES}
    if path.exists():
        with np.load(path,allow_pickle=False) as archive:
            if json.loads(archive["checks"].item())==checks and np.array_equal(archive["id"],test.id):
                return tuple(normalized(archive[key],len(test)) for key in NAMES[1:])
    print("Inferencia CPU histórica de ALBERT Base sobre 8500 reseñas", flush=True)
    _, ap=predict_albert(root/FINAL_REFERENCES[1],test.text,device="cpu",batch_size=24)
    print("ALBERT completado. Inferencia CPU de GRU y logística", flush=True)
    _, gp=predict_gru(root/FINAL_REFERENCES[2],test.text)
    vec,model=load_logit(root,"final")
    lprob=model.predict_proba(vec.transform(test.text))
    old=pd.read_csv(root/FINAL_REFERENCES[-1]).set_index("id").loc[test.id]
    oldpred=combine([ap,gp,lprob],[4/7,1/7,2/7],1.2).argmax(axis=1)
    if not np.array_equal(oldpred,old.label):
        raise ValueError(f"La inferencia CPU difiere del archivo histórico en {np.sum(oldpred != old.label)} filas")
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,checks=json.dumps(checks),id=test.id,ALBERT=ap,GRU=gp,logistica=lprob)
    os.replace(temp,path)
    print("Caché verificada contra el CSV histórico completo",flush=True)
    return ap,gp,lprob


def select_and_export(root, run, p_dev, p_hold, p_test):
    """Escribe un único CSV destinado a Kaggle, devuelve el dict de seleccion.json."""
    root, run = Path(root).resolve(), Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    from red_neuronal_texto import configure_cpu

    configure_cpu(4)
    dev, hold, test, fold0 = input_frames(root)
    new_dev = normalized(p_dev, len(dev))
    new_hold = normalized(p_hold, len(hold))
    new_test = normalized(p_test, len(test))
    y = dev.label.to_numpy()
    group = dev.text.str.normalize("NFKC").str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    grouping = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=28112026)
    first, second = next(grouping.split(dev.id, y, groups=group))
    if set(group.iloc[first]) & set(group.iloc[second]):
        raise ValueError("Cruce de grupos entre mitades de validación")
    half = np.zeros(len(y), dtype=np.int8)
    half[second] = 1
    oof = pd.read_csv(root / "resultados/Ensamble_oof.csv")
    if not oof.id[fold0].reset_index(drop=True).equals(dev.id):
        raise ValueError("Orden OOF inesperado")
    with np.load(root / "resultados/mejora_20261115/probabilidades_oof.npz") as archive:
        lp = archive["logit_C2"][fold0]
    components = [new_dev, np.load(root / HISTORY / "albert_validacion.npy"),
                  oof.loc[fold0, [f"RedNeuronal_p{i}" for i in range(3)]].to_numpy(), lp]
    components = [normalized(a, len(dev)) for a in components]
    hist_weights = [0,4/7,1/7,2/7]
    hist_dev = combine(components, hist_weights, 1.2)
    hist_summary = json.loads((root / HISTORY / "resumen.json").read_text(encoding="utf-8"))
    if abs(f1(y, hist_dev.argmax(axis=1))-hist_summary["selection"]["f1_validation"]) > 1e-8:
        raise ValueError("La reconstrucción de validación no coincide con el ensamble histórico")
    best, grid, cross = tune(components, y, half)
    w = best["weights"]
    multiplier = best["neutral_multiplier"]
    selected_dev = combine(components,w,multiplier)
    results = dict(weights=dict(zip(NAMES,w)), neutral_multiplier=multiplier, selection=best,
                   selection_criterion="Media F1 macro de 2 mitades estratificadas por grupo del fold0. Al menos tres pesos >=0,05.",
                   candidates=len(grid), half_sizes=np.bincount(half).tolist(),
                   cross_half=cross, cross_half_mean=float(np.mean([r["f1"] for r in cross])),
                   validation={name: metrics(y, prob) for name,prob in
                               [("nuevo_solo",new_dev),("historico",hist_dev),("ensamble",selected_dev)]})
    # La búsqueda ya terminó. El holdout se usa para seguimiento. Se evita una
    # segunda inferencia de ALBERT local al invertir la combinación almacenada.
    cached = pd.read_csv(root / HISTORY / "predicciones_locales.csv").set_index("id").loc[hold.id]
    hist_hold = normalized(cached[PROB_COLUMNS],len(hold))
    gru_frame = pd.read_csv(root / "resultados/test_local_RedNeuronal.csv").set_index("id").loc[hold.id]
    gp_hold = normalized(gru_frame[[f"prob_{i}" for i in range(3)]],len(hold))
    vectorizer,logit = load_logit(root,"evaluacion_local")
    lp_hold = normalized(logit.predict_proba(vectorizer.transform(hold.text)),len(hold))
    raw_hist_hold = adjust(hist_hold,1/1.2)
    ap_hold = normalized((7*raw_hist_hold-gp_hold-2*lp_hold)/4,len(hold))
    hcomponents = [new_hold,ap_hold,gp_hold,lp_hold]
    if not np.allclose(combine(hcomponents,hist_weights,1.2),hist_hold,atol=2e-6):
        raise ValueError("Falló la reconstrucción de las probabilidades del holdout")
    py = hold.label.to_numpy()
    selected_hold = combine(hcomponents,w,multiplier)
    results["holdout"] = {name:metrics(py,prob) for name,prob in
                          [("nuevo_solo",new_hold),("historico",hist_hold),("ensamble",selected_hold)]}
    if abs(results["holdout"]["historico"]["f1_macro"]-hist_summary["local"]["f1_macro"])>1e-8:
        raise ValueError("Métrica histórica del holdout inconsistente")
    ap_test,gp_test,lp_test=precompute_test(root,run)
    tcomponents=[normalized(a,len(test)) for a in [new_test,ap_test,gp_test,lp_test]]
    hist_test=combine(tcomponents,hist_weights,1.2).argmax(axis=1)
    old_csv=pd.read_csv(root / "submissions/submission_mejora_albert_base.csv").set_index("id").loc[test.id]
    if not np.array_equal(hist_test,old_csv.label):
        raise ValueError("Los componentes finales no reproducen el CSV histórico")
    selected_test=combine(tcomponents,w,multiplier)
    sample=pd.read_csv(root / "datos/sample_submission.csv")
    sub=pd.DataFrame({"id":test.id,"label":selected_test.argmax(axis=1)}).set_index("id").loc[sample.id].reset_index()
    if sub.shape!=(8500,2) or not sub.id.equals(sample.id) or not sub.id.is_unique or set(sub.label)!={0,1,2}:
        raise ValueError("CSV de Kaggle inválido")
    refs=["datos/train.csv","datos/test.csv","datos/sample_submission.csv","resultados/particiones.csv",
          "resultados/Ensamble_oof.csv","resultados/mejora_20261115/probabilidades_oof.npz",
          str(HISTORY/"albert_validacion.npy"),str(HISTORY/"predicciones_locales.csv"),
          "resultados/test_local_RedNeuronal.csv","submissions/submission_mejora_albert_base.csv",
          "modelos/transformer_base_20261115/ALBERT_busqueda_0.joblib",
          "modelos/transformer_base_20261115/ALBERT_final.joblib","modelos/RedNeuronal_A_fold0.joblib",
          "modelos/RedNeuronal_evaluacion_local.joblib","modelos/RedNeuronal_final.joblib",
          "modelos/mejora_20261115/mixed_vectorizer_fold0.joblib","modelos/mejora_20261115/logit_C2_fold0.joblib",
          "modelos/mejora_20261115/EnsambleLineal_evaluacion_local.joblib","modelos/mejora_20261115/EnsambleLineal_final.joblib"]
    results["references_sha256"]={Path(key).as_posix():sha256(root/key) for key in refs}
    csv_path=run/"submission_ensamble_20261128.csv"
    tmp=csv_path.with_suffix(".tmp")
    sub.to_csv(tmp,index=False)
    os.replace(tmp,csv_path)
    results.update(csv=csv_path.name,csv_sha256=sha256(csv_path),rows=len(sub),
                   changed_from_previous=int((hist_test!=selected_test.argmax(axis=1)).sum()),
                   prediction_counts={str(i):int((sub.label==i).sum()) for i in range(3)},
                   kaggle_public=None,model_order=list(NAMES))
    np.savez_compressed(run/"predicciones_seleccion.npz",dev_id=dev.id,dev_y=y,half=half,dev=np.stack(components),
                        dev_selected=selected_dev,hold_id=hold.id,hold_y=py,hold=np.stack(hcomponents),
                        hold_selected=selected_hold,test_id=test.id,test=np.stack(tcomponents),test_selected=selected_test)
    (run/"grilla_seleccion.json").write_text(json.dumps(grid,indent=2),encoding="utf-8")
    (run/"seleccion.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")
    return results
