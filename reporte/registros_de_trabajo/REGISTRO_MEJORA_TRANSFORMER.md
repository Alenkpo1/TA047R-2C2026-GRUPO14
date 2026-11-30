## Anexo - Experimentos de mejora del 15/11/2026

La captura aportada por el usuario muestra líder 0,73652 y mejor del Grupo 14 0,69239. El usuario confirmó que submission_ensamble.csv obtuvo 0,69116. Son puntajes públicos informados, sin verificación directa ni fecha de subida conocida. Se busca una mejora mediante validación, sin prometer un nuevo récord.

## 1. Ensamble lineal: experimento descartado

Se compararon SVM lineal, logística OVR y una adaptación NB-logística OVR inspirada en Wang y Manning (2012). TF-IDF combinó palabras (1,2), máximo 150.000 términos, con caracteres char_wb (3,5), máximo 150.000 y peso 0,6. NB-logística usó conteos binarios (1,2), máximo 200.000, razones NB por clase contra el resto y regresión logística. No es la implementación exacta de NB-SVM.

Se ajustaron 2 valores de C por familia en los 3 folds históricos de desarrollo: 18 clasificadores. Vocabulario, IDF y razones NB se aprendieron dentro del fold. Luego se evaluaron 990 combinaciones de pesos, temperatura SVM y multiplicador neutro sobre OOF. La búsqueda sobre las mismas predicciones introduce sesgo de selección.

Elegidos: NB-logística C=1, SVM C=0,5, logística C=2; pesos 1:2:4, temperatura SVM 2 y multiplicador neutro 1,2. F1 CV de selección 0,66877; seguimiento local 0,67491. No superó el ensamble anterior local 0,68767 y no se recomienda su CSV como mejora. Se guardan notebook, modelos y resultados.

## 2. Transformer elegido y justificación

Se ajustaron ALBERT Tiny y ALBERT Base español de DCC UChile. Las revisiones fijas son 6af62f921e5c06d542f24fc0353aa3a766395dbe y 29e7bc60a782e76b887409a47bd81da7077403dc, respectivamente. Son transformers preentrenados para lenguaje en español; la cabeza de sentimiento se inicializa al azar. Se ajustan todos sus parámetros exclusivamente con las etiquetas de train, sin un modelo ya entrenado en sentimientos de Amazon.

Tiny: embeddings 128, hidden 312, 4 capas compartidas, 12 cabezas y feed-forward 1248. Base: embeddings 128, hidden 768, 12 capas compartidas, 12 cabezas y feed-forward 3072. Parámetros: 5345075 y 11813891. Tokenizer SentencePiece fijo de 31.000 entradas, hasta 96 subpalabras y padding dinámico. No se entrenó BETO base. La elección final es ALBERT Base por validación de desarrollo.

## 3. Búsqueda y límites de evaluación

Se usó el fold 0 de desarrollo: 27.192 filas de ajuste y 13.618 de validación, sin grupos compartidos. Tiny: LR 0,0001/0,00005 y 5 épocas. Base: LR fija 0,00003 y selección entre 1, 2 y 3 épocas. El mejor checkpoint se guarda por F1 macro. Es 1 validación agrupada, no media de 3 folds. El holdout no decide tasa, época ni pesos.

| Red / LR | Época | F1 validación | Ajuste en s |
| --- | --- | --- | --- |
| Tiny 0.0001 | 3 | 0,67742 | 141.1 |
| Tiny 5e-05 | 3 | 0,67684 | 142.2 |
| Base 3e-05 | 2 | 0,70621 | 970.0 |

AdamW, weight_decay 0,01; Tiny: lote 16 y acumulación 2; Base: lote 8 y acumulación 4. Clipping 1, warmup 10%, descenso lineal, CrossEntropy con pesos 1:2:1. Métricas macro sin pesos. Semillas fijadas; PyTorch 2.8.0+cu126 en GTX 1650 SUPER, instalado aparte. CPU disponible para inferencia.

Se comparó ALBERT solo con mezclas ALBERT:GRU:logística. La GRU A fold 0 y la logística C=2 fueron ajustadas sin las filas de esa validación; se reutilizan sus probabilidades OOF. Se exploraron pesos ALBERT en {2,4,8,16,32}, GRU y logística en {1,2}, y multiplicador neutro en {0,9;1;1,1;1,2}. También se incluyó ALBERT solo. No se usó el holdout para elegir entre ellas.

Selección: pesos ALBERT:GRU:logística [4, 1, 2], multiplicador neutro 1,2, F1 de validación 0,70886. Tasa elegida 3e-05 y 2 épocas de reajuste.

Esta validación participa en elegir tasa, checkpoint, mezcla y multiplicador. Los hiperparámetros base GRU/logística ya habían usado CV. No se presenta como evaluación independiente ni CV anidada. El holdout fue observado en etapas anteriores y sus resultados se consideran seguimiento. No hay un test local nuevo intacto.

Auditoría de límites: se amplió el multiplicador neutro a 0,7-1,5, en pasos de 0,1, usando sólo validación de desarrollo. Las 189 combinaciones comprobadas por tamaño no cambiaron ninguno de los óptimos. Se guarda la auditoría en las notebooks; no agrega una evaluación independiente.

## 4. Seguimiento local

Tiny se reajustó sobre 40.810 filas de desarrollo. En Base se conserva el checkpoint de búsqueda, ajustado en 27.192 filas, para evitar un reajuste local costoso. Sus componentes GRU/logística locales usaron 40.810. Todos excluyen las 10.190 filas del holdout. Los tamaños de ajuste difieren: la comparación es descriptiva. Ambos modelos de entrega sí se reajustan sobre las 51.000 filas.

## 5. Errores y comparación

| Pipeline | F1 macro | Precisión | Recall | Accuracy |
| --- | --- | --- | --- | --- |
| GRU anterior | 0,66991 | 0,67233 | 0,67109 | 0,71531 |
| Ensamble anterior | 0,68767 | 0,68831 | 0,68796 | 0,73670 |
| Ensamble lineal | 0,67491 | 0,67568 | 0,67576 | 0,72218 |
| ALBERT Tiny / mezcla | 0,69904 | 0,69955 | 0,69901 | 0,75221 |
| ALBERT Base / mezcla | 0,71866 | 0,72459 | 0,72631 | 0,75093 |

| Clase | Precisión | Recall | F1 | Soporte |
| --- | --- | --- | --- | --- |
| 0 | 0,85841 | 0,75451 | 0,80312 | 4098 |
| 1 | 0,42954 | 0,60934 | 0,50388 | 1971 |
| 2 | 0,88581 | 0,81509 | 0,84898 | 4121 |

| Real / predicha | 0 negativa | 1 neutra | 2 positiva |
| --- | --- | --- | --- |
| 0 | 3092 | 938 | 68 |
| 1 | 405 | 1201 | 365 |
| 2 | 105 | 657 | 3359 |

Diferencia de F1 macro local frente al ensamble anterior: 0,03099. Son pipelines completos con varias modificaciones; no se atribuye la diferencia sólo al tamaño, tokenización o representación. La decisión de entrega se apoya en la validación de desarrollo y se describe junto con sus límites. El score público de esta mejora queda pendiente.

## 6. Reproducción y entrega

Notebooks ejecutadas: CHP4_ENTREGA_TRANSFORMER y TRANSFORMER_BASE, prefijo TA047R_TP2_GRUPO14. Fuente: src/transformer_sentimiento.py. modelos/ incluye preentrenamientos, tokenizers y bundles con arquitectura, pesos NumPy y componentes completos; no requieren rutas externas a modelos. Se conservan los experimentos anteriores.

CSV recomendado: submission_mejora_albert_base.csv, 8.500 filas id,label ordenadas como sample_submission.csv. Se eligió ALBERT Base por validación de desarrollo. El reajuste final usa las 51.000 filas. Se verifican formato y reproducción desde el bundle. Subida, score público y horas reales del equipo siguen pendientes.

## Fuentes

DCC UChile: https://huggingface.co/dccuchile/albert-tiny-spanish y https://huggingface.co/dccuchile/albert-base-spanish. Lan et al. (2019), ALBERT: https://arxiv.org/abs/1909.11942. Documentación: https://huggingface.co/docs/transformers/model_doc/albert. Wang y Manning (2012): https://aclanthology.org/P12-2018/. SVM y TF-IDF: scikit-learn. Enunciado y materiales TA047 TP2.
