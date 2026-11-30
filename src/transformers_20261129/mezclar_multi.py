"""Mezcla de varios encoders nuevos con los componentes del 28/11.

Selección SOLO con el fold 0 de desarrollo (media de las dos mitades del 28/11).
Control justo: la misma grilla y el mismo criterio sin los modelos nuevos.
Desde la raíz del repositorio:
  python src/transformers_20261129/mezclar_multi.py --nuevos xlmr_large_kaggle/semilla1 --salida large
Los nombres de --nuevos son subcarpetas de resultados/ con p_dev.npy, p_hold.npy y p_test.npy
(o p_test_dev.npy si no hay modelo final). La salida se escribe en resultados/mezclas_20261129/.
"""
import argparse, itertools, json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # raíz del repositorio
RES = ROOT / "resultados"
SALIDAS = RES / "mezclas_20261129"
MULTS = (0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0)


def f1(y, pred):
    m = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    d = m.sum(0) + m.sum(1)
    return float(np.divide(2 * m.diagonal(), d, out=np.zeros(3), where=d != 0).mean())


def per_class(y, pred):
    m = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    return [round(float(x), 5) for x in 2 * m.diagonal() / (m.sum(0) + m.sum(1))]


def mix(comps, w, mult):
    return (sum(wi * c for wi, c in zip(w, comps)) * np.array([1.0, mult, 1.0])).argmax(1)


def compositions(n_parts, total=10):
    for cut in itertools.combinations(range(total + n_parts - 1), n_parts - 1):
        prev, parts = -1, []
        for c in cut + (total + n_parts - 1,):
            parts.append(c - prev - 1); prev = c
        yield tuple(p / total for p in parts)


def evaluar(nuevos, boot_n=2000):
    """Selecciona la mezcla con y sin los modelos nuevos y devuelve (resumen, predicción de test en orden de sample_submission)."""
    z = np.load(RES / "robertuito_20261128/predicciones_seleccion.npz")
    root = ROOT
    df, test = pd.read_csv(root / "datos/train.csv"), pd.read_csv(root / "datos/test.csv")
    sample = pd.read_csv(root / "datos/sample_submission.csv")
    parts = pd.read_csv(root / "resultados/particiones.csv")
    val = np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.eq(0))
    hold = np.flatnonzero(parts.partition.eq("test_local"))
    assert np.array_equal(z["dev_id"], df.id.values[val]) and np.array_equal(z["hold_id"], df.id.values[hold])
    assert np.array_equal(z["test_id"], test.id.values)
    ydev, yhold, half = z["dev_y"], z["hold_y"], z["half"]
    names, D, H, T, finals = [], [], [], [], {}
    for d in nuevos:
        run = RES / d
        tp = run / "p_test.npy"
        finals[d] = tp.exists()
        names.append(d); D.append(np.load(run / "p_dev.npy")); H.append(np.load(run / "p_hold.npy"))
        T.append(np.load(tp if tp.exists() else run / "p_test_dev.npy"))
    k = len(names)
    names += ["RoBERTuito", "ALBERT", "logistica"]
    for i in (0, 1, 3):
        D.append(z["dev"][i]); H.append(z["hold"][i]); T.append(z["test"][i])

    def halves(pred):
        return [f1(ydev[half == h], pred[half == h]) for h in (0, 1)]

    def select(allow_new):
        rows = []
        for w in compositions(len(D)):
            if not allow_new and any(w[:k]):
                continue
            if allow_new and not any(w[:k]):
                continue
            for m in MULTS:
                hv = halves(mix(D, w, m))
                rows.append((float(np.mean(hv)), min(hv), -abs(m - 1), w, m))
        rows.sort(reverse=True)
        return rows[0], len(rows)

    rep = {"componentes": names, "test_de_modelo_final": finals, "solos": {}}
    for i, n in enumerate(names[:k]):
        rep["solos"][n] = {"dev": f1(ydev, D[i].argmax(1)), "hold": f1(yhold, H[i].argmax(1)),
                           "hold_por_clase": per_class(yhold, H[i].argmax(1))}
    (s1, _, _, w1, m1), n1 = select(True)
    (s0, _, _, w0, m0), n0 = select(False)
    p1, p0 = mix(H, w1, m1), mix(H, w0, m0)
    base_hold = z["hold_selected"].argmax(1)
    rep["con_nuevos"] = {"pesos": dict(zip(names, w1)), "mult": m1, "dev_mitades": s1, "candidatas": n1,
                         "hold": f1(yhold, p1), "hold_por_clase": per_class(yhold, p1)}
    rep["sin_nuevos"] = {"pesos": dict(zip(names, w0)), "mult": m0, "dev_mitades": s0, "candidatas": n0, "hold": f1(yhold, p0)}
    rep["actual_28nov"] = {"hold": f1(yhold, base_hold)}
    norm = lambda t: re.sub(r"\s+", " ", str(t).lower()).strip()
    g = pd.factorize(pd.Series(df.text.values[hold]).map(norm))[0]
    members = [np.flatnonzero(g == j) for j in range(g.max() + 1)]
    rng = np.random.default_rng(0)
    def boot(a, b):
        diffs = []
        for _ in range(boot_n):
            ix = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            diffs.append(f1(yhold[ix], a[ix]) - f1(yhold[ix], b[ix]))
        diffs = np.array(diffs)
        return {"p_mejora": float((diffs > 0).mean()), "dif_media": float(diffs.mean()),
                "ic90": [float(np.quantile(diffs, .05)), float(np.quantile(diffs, .95))]}
    rep["boot_vs_sin_nuevos"] = boot(p1, p0)
    rep["boot_vs_actual"] = boot(p1, base_hold)
    rep["decision"] = {"dev": s1 >= s0 + 0.004, "bootstrap": rep["boot_vs_sin_nuevos"]["p_mejora"] >= 0.90}
    rep["decision"]["pasa"] = all(rep["decision"].values())
    pred = mix(T, w1, m1)
    s = pd.DataFrame({"id": test.id.values, "label": pred}).set_index("id").loc[sample.id].reset_index()
    assert len(s) == 8500 and s.label.isin([0, 1, 2]).all()
    prev = pd.read_csv(ROOT / "submissions/submission_ensamble_20261128.csv").set_index("id").loc[sample.id].label.values
    rep["csv"] = {"cambios_vs_28nov": int((s.label.values != prev).sum()),
                  "conteo": np.bincount(s.label.values, minlength=3).tolist()}
    return rep, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuevos", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--salida", default="mezcla_multi")
    args = ap.parse_args()
    rep, s = evaluar(args.nuevos, args.boot)
    SALIDAS.mkdir(parents=True, exist_ok=True)
    out = SALIDAS / f"submission_{args.salida}.csv"
    s.to_csv(out, index=False)
    rep["csv"]["archivo"] = out.name
    (SALIDAS / f"resumen_{args.salida}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
