"""Decide si BETO entra y genera las submissions.

Usa las probabilidades guardadas del 28/11 (RoBERTuito, ALBERT, GRU, logística)
en resultados/robertuito_20261128/predicciones_seleccion.npz y las de BETO de
resultados/beto_20261129/. Selecciona SOLO con el fold 0 de desarrollo
(media de las dos mitades ya definidas el 28/11) y mira el seguimiento una vez.

  python src/transformers_20261129/mezclar_beto.py  (primer criterio, usado solo para BETO; reemplazado por mezclar_multi.py)
"""
import argparse, itertools, json, re
from pathlib import Path
import numpy as np
import pandas as pd

TP2 = Path(__file__).resolve().parents[2]  # raíz del repositorio
MULTS = (0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0)  # ampliada tras ver la época 1: BETO subpredice neutras


def f1(y, pred):
    m = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    d = m.sum(0) + m.sum(1)
    return float(np.divide(2 * m.diagonal(), d, out=np.zeros(3), where=d != 0).mean())


def per_class(y, pred):
    m = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    d = m.sum(0) + m.sum(1)
    return [round(float(x), 5) for x in 2 * m.diagonal() / d], m.tolist()


def mix(comps, w, mult):
    p = sum(wi * c for wi, c in zip(w, comps)) * np.array([1.0, mult, 1.0])
    return p.argmax(1)


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def grids(betos=(3, 4, 5, 6, 7, 10)):
    # (BETO, RoBERTuito, ALBERT, logística) en décimos.
    for b in betos:
        r = 10 - b
        for rob, alb in itertools.product(range(r + 1), repeat=2):
            lo = r - rob - alb
            if lo >= 0:
                yield tuple(x / 10 for x in (b, rob, alb, lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beto", type=Path, default=TP2 / "resultados/beto_20261129")
    ap.add_argument("--prev", type=Path, default=TP2 / "resultados/robertuito_20261128/predicciones_seleccion.npz")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    out = args.beto
    z = np.load(args.prev)
    root = TP2
    df, test = pd.read_csv(root / "datos/train.csv"), pd.read_csv(root / "datos/test.csv")
    parts = pd.read_csv(root / "resultados/particiones.csv")
    val = np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.eq(0))
    hold = np.flatnonzero(parts.partition.eq("test_local"))
    assert np.array_equal(z["dev_id"], df.id.values[val]) and np.array_equal(z["hold_id"], df.id.values[hold])
    assert np.array_equal(z["test_id"], test.id.values)
    ydev, yhold, half = z["dev_y"], z["hold_y"], z["half"]

    bd, bh = np.load(out / "p_dev.npy"), np.load(out / "p_hold.npy")
    final = (out / "p_test.npy").exists()
    bt = np.load(out / ("p_test.npy" if final else "p_test_dev.npy"))
    assert bd.shape == (len(val), 3) and bh.shape == (len(hold), 3) and bt.shape == (len(test), 3)
    # componentes previos: índices 0=RoBERTuito, 1=ALBERT, 2=GRU, 3=logística
    D = [bd, z["dev"][0], z["dev"][1], z["dev"][3]]
    H = [bh, z["hold"][0], z["hold"][1], z["hold"][3]]
    T = [bt, z["test"][0], z["test"][1], z["test"][3]]
    base_dev, base_hold = z["dev_selected"].argmax(1), z["hold_selected"].argmax(1)
    rep = {"usa_modelo_final_para_test": final}

    def halves(pred):
        return [f1(ydev[half == h], pred[half == h]) for h in (0, 1)]

    rep["control"] = {"mezcla_actual_dev_mitades": float(np.mean(halves(base_dev))),
                      "mezcla_actual_hold": f1(yhold, base_hold),
                      "robertuito_solo_dev": f1(ydev, D[1].argmax(1)), "robertuito_solo_hold": f1(yhold, H[1].argmax(1))}
    rep["beto_solo"] = {"dev": f1(ydev, bd.argmax(1)), "hold": f1(yhold, bh.argmax(1)),
                        "hold_por_clase_y_matriz": per_class(yhold, bh.argmax(1))}
    # complementariedad con RoBERTuito en seguimiento
    rb, bb = H[1].argmax(1), bh.argmax(1)
    rep["vs_robertuito_hold"] = {"desacuerdo": float(np.mean(rb != bb)),
                                 "beto_corrige": int(np.sum((rb != yhold) & (bb == yhold))),
                                 "beto_rompe": int(np.sum((rb == yhold) & (bb != yhold)))}

    def select(betos):
        rows = []
        for w in grids(betos):
            for m in MULTS:
                hv = halves(mix(D, w, m))
                rows.append((float(np.mean(hv)), min(hv), -abs(m - 1), w, m))
        rows.sort(reverse=True)
        return rows
    rows = select((3, 4, 5, 6, 7, 10))
    score, _, _, w, m = rows[0]
    best_hold = mix(H, w, m)
    # control justo: misma grilla y criterio, sin BETO
    s0, _, _, w0, m0 = select((0,))[0]
    ctrl_hold = mix(H, w0, m0)
    rep["control"]["mezcla_sin_beto_misma_grilla"] = {"pesos": w0, "mult": m0, "dev_mitades": s0,
                                                      "hold": f1(yhold, ctrl_hold)}
    rep["mezcla_elegida"] = {"pesos_BETO_RoBERTuito_ALBERT_logistica": w, "multiplicador_neutro": m,
                             "dev_mitades": score, "candidatas": len(rows), "hold": f1(yhold, best_hold),
                             "hold_por_clase_y_matriz": per_class(yhold, best_hold)}
    # solo BETO con multiplicador (elegido en dev)
    sm = max(MULTS, key=lambda mm: np.mean(halves(mix([bd], [1.0], mm))))
    rep["beto_solo_mult"] = {"mult": sm, "dev_mitades": float(np.mean(halves(mix([bd], [1.0], sm)))),
                             "hold": f1(yhold, mix([bh], [1.0], sm))}

    # bootstrap pareado por grupo de texto (seguimiento) contra la mezcla actual
    g = pd.factorize(pd.Series(df.text.values[hold]).map(norm))[0]
    rng = np.random.default_rng(0); groups = np.unique(g); members = [np.flatnonzero(g == k) for k in groups]
    def boot(pred, ref):
        wins = 0; diffs = []
        for _ in range(args.boot):
            ix = np.concatenate([members[k] for k in rng.integers(0, len(groups), len(groups))])
            d = f1(yhold[ix], pred[ix]) - f1(yhold[ix], ref[ix]); diffs.append(d); wins += d > 0
        return {"p_mejora": wins / args.boot, "dif_media": float(np.mean(diffs)),
                "ic90": [float(np.quantile(diffs, .05)), float(np.quantile(diffs, .95))]}
    rep["bootstrap_mezcla_vs_sin_beto"] = boot(best_hold, ctrl_hold)
    rep["bootstrap_mezcla_vs_actual"] = boot(best_hold, base_hold)
    rep["bootstrap_beto_solo_vs_actual"] = boot(mix([bh], [1.0], sm), base_hold)

    # criterio declarado antes de ver resultados
    c1 = rep["beto_solo"]["dev"] >= 0.7072 or score >= s0 + 0.004
    c2 = rep["bootstrap_mezcla_vs_sin_beto"]["p_mejora"] >= 0.90
    rep["decision"] = {"criterio_dev": bool(c1), "criterio_bootstrap": bool(c2), "pasa": bool(c1 and c2)}

    # submissions
    sample = pd.read_csv(root / "datos/sample_submission.csv")
    assert set(sample.id) == set(test.id)
    def write(name, pred):
        s = pd.DataFrame({"id": test.id.values, "label": pred}).set_index("id").loc[sample.id].reset_index()
        assert len(s) == 8500 and s.label.isin([0, 1, 2]).all()
        s.to_csv(out / name, index=False); return name
    files = [write("submission_beto_mezcla.csv", mix(T, w, m)), write("submission_beto_solo.csv", mix([bt], [1.0], sm))]
    # variante: textos de test idénticos (normalizados) a train con etiqueta unánime
    tr = pd.DataFrame({"k": df.text.map(norm), "y": df.label})
    agg = tr.groupby("k").y.agg(["nunique", "first"])
    uni = agg[agg["nunique"] == 1]["first"]
    pred = mix(T, w, m).copy(); keys = test.text.map(norm); hit = keys.isin(uni.index).values
    new = np.where(hit, keys.map(uni).fillna(-1).astype(int).values, pred)
    rep["duplicados_test"] = {"coinciden": int(hit.sum()), "cambian": int(np.sum(new != pred))}
    files.append(write("submission_beto_mezcla_dups.csv", new))
    prev_csv = pd.read_csv(TP2 / "submissions/submission_ensamble_20261128.csv").set_index("id").loc[sample.id].label.values
    rep["cambios_vs_csv_28nov"] = {f: int(np.sum(pd.read_csv(out / f).label.values != prev_csv)) for f in files}
    (out / "resumen_beto.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not final:
        print("\nOJO: test viene del modelo de desarrollo (27k filas). Para el envío definitivo corré --stage final.")


if __name__ == "__main__":
    main()
