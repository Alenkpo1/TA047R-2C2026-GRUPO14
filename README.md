# TP2 · Ciencia de Datos (TA047) · Grupo 14

Clasificación de sentimiento de reseñas de Amazon en español (0 = negativa, 1 = neutra, 2 = positiva), medida con F1 macro.
Competencia de Kaggle: `2026-2-c-tp-02-ciencia-de-datos`.

Integrantes: Alén Santiago Calandria, Sol Yohara Szinvelski, Gustavo Alfredo Garay Alvarado, Matias Sosa y Oriol Fontanals Layos.

**Resultado final:** ensamble de XLM-RoBERTa large (0,5), RoBERTuito (0,1), ALBERT Base (0,2) y regresión logística TF-IDF (0,2), con la clase neutra multiplicada por 1,3.
Obtuvo F1 macro 0,74390 en el seguimiento local y **0,74764 en el tablero público de Kaggle** (archivo `submissions/submission_xlmr_large_mezcla.csv`).

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `notebooks/` | Notebooks de entrega, ejecutadas y con salidas (ver tabla siguiente) |
| `reporte/` | Informe final (`TA047R_TP2_GRUPO14_REPORTE.pdf` y `.docx`), versiones anteriores y registros de trabajo |
| `datos/` | `train.csv`, `test.csv` y `sample_submission.csv` de la competencia |
| `src/` | Código de apoyo que importan las notebooks y los scripts de entrenamiento de los transformers |
| `modelos/` | Modelos entrenados de los checkpoints 1 a 4 (N1 a N4) y checkpoints preentrenados de ALBERT |
| `resultados/` | Partición (`particiones.csv`), métricas, historiales y probabilidades guardadas de cada modelo |
| `submissions/` | Todos los CSV generados para Kaggle |


## Notebooks

| Notebook | Contenido | Nombre anterior |
| --- | --- | --- |
| `CHP1_ENTREGA` | Análisis exploratorio y preprocesamiento | — |
| `CHP2_ENTREGA` | Naive Bayes y Random Forest, partición agrupada por texto | — |
| `CHP3_ENTREGA` | XGBoost y red neuronal GRU (PyTorch) | — |
| `CHP4_ENTREGA_N1` | Ensamble Soft Voting NB + RF + XGB + GRU | `CHP4_ENTREGA` |
| `CHP4_ENTREGA_N2` | Ensamble lineal (SVM, logística, NB-logística) | `CHP4_ENTREGA_MEJORA` |
| `CHP4_ENTREGA_N3` | ALBERT Tiny en español | `CHP4_ENTREGA_TRANSFORMER` |
| `CHP4_ENTREGA_N4` | ALBERT Base en español y mezcla | `CHP4_ENTREGA_TRANSFORMER_BASE` |
| `CHP4_ENTREGA_N5` | RoBERTuito y mezcla del 28/11 | `Mejora_20261128/..._MEJORA` |
| `CHP4_ENTREGA_N6` | BETO y XLM-RoBERTa base | nueva (audita `src/transformers_20261129`) |
| `CHP4_ENTREGA_N7` | **XLM-RoBERTa large (Kaggle) y ensamble final** | nueva |

Todas usan la misma partición agrupada por texto normalizado (`resultados/particiones.csv`, SHA-256 `8f9580dd…`): tres folds de desarrollo (40.810 reseñas) y un seguimiento local de 10.190 reseñas que no se usa para elegir nada.

Las notebooks N5, N6 y N7 cargan los modelos entrenados o sus probabilidades guardadas. Recalculan las métricas, repiten la selección de la mezcla y reconstruyen los CSV enviados, verificando con `assert` que coincidan con lo guardado. Cada una tiene al final una celda con `reentrenar = False` que repite el entrenamiento completo si se cambia a `True` (requiere GPU).

## Cómo reproducir

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/
```

Se usó Python 3.12. Las notebooks se ejecutan desde la carpeta `notebooks/` o desde la raíz del repo. Los checkpoints preentrenados de Hugging Face (BETO, XLM-R, RoBERTuito) se descargan con la revisión fijada que figura en cada `training.json`.

Recursos de cómputo:
- Modelos clásicos, GRU, ALBERT, RoBERTuito, BETO y XLM-R base: GPU local GTX 1650 SUPER (4 GB).
- XLM-R large: notebook de Kaggle con 2 GPU T4. El código ejecutado está en `src/transformers_20261129/kaggle/`, y N7 verifica que la celda pegada en Kaggle contiene exactamente ese script y esta partición.



## Puntajes en Kaggle (tablero público)

| Archivo | Modelo | F1 macro |
| --- | --- | --- |
| `submission_naive_bayes.csv` | Naive Bayes | 0,65792 |
| `submission_random_forest.csv` | Random Forest | 0,63999 |
| `submission_xgboost.csv` | XGBoost | 0,63808 |
| `submission_red_neuronal.csv` | GRU | 0,68322 |
| `submission_ensamble.csv` | Soft Voting (N1) | 0,69116 |
| `submission_mejora_albert_base.csv` | Mezcla con ALBERT Base (N4) | 0,72989 |
| `submission_ensamble_20261128.csv` | Mezcla con RoBERTuito (N5) | 0,72997 |
| `submission_xlmr.csv` | Mezcla con XLM-R base (N6) | 0,73003 |
| **`submission_xlmr_large_mezcla.csv`** | **Ensamble final (N7)** | **0,74764** |

Los puntajes de XGBoost y GRU se verificaron comparando por SHA-256 los CSV del repo con los descargados del tablero (`resultados/verificacion_kaggle/`). El detalle está en `resultados/registro_submissions.csv`.
