# Registro de XGBoost del 01 de noviembre de 2026

Se incorpora XGBoost a la entrega principal y al informe acumulado. Naive Bayes y Random Forest conservan sus resultados, modelos y CSV anteriores.

## Datos y evaluación

51.000 reseñas de entrenamiento, 8.500 de test de Kaggle. Se reutilizan 40.810 reseñas de desarrollo, 10.190 de test local y los 3 folds por grupos de textos normalizados. No se cruzan grupos repetidos. La selección usa exclusivamente F1 macro en CV. La evaluación local es seguimiento sobre un holdout ya observado, no una nueva prueba independiente.

## Representación y búsqueda

BoW con conteos frente a TF-IDF sublineal y norma L2. Unigramas y bigramas, min_df=3, máximo 20.000 términos, minúsculas, acentos conservados y negaciones retenidas. Vocabulario e IDF ajustados dentro de cada fold; matrices dispersas.

XGBClassifier con n_estimators 300/600 y max_depth 4/6: 8 configuraciones totales y 24 ajustes de CV, más 2 reajustes. Los parámetros fijos y sus justificaciones están en la notebook y el informe. No se usaron ponderación de clases, ajuste de umbrales ni early stopping sobre el test local.

| Representación | Mejor F1 CV | Desvío entre folds | F1 de entrenamiento CV | Búsqueda en segundos |
| --- | --- | --- | --- | --- |
| BoW | 0,62830 | 0,00213 | 0,77407 | 276.2 |
| TFIDF | 0,62642 | 0,00166 | 0,81195 | 1353.6 |

Seleccionado: BoW. Parámetros buscados: `{"model__max_depth": 6, "model__n_estimators": 600}`.

Parámetros fijos: `{"objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss", "learning_rate": 0.1, "min_child_weight": 3, "subsample": 0.9, "colsample_bytree": 0.85, "reg_lambda": 3, "tree_method": "hist", "max_bin": 64, "device": "cpu", "n_jobs": 8, "random_state": 2026, "verbosity": 0}`.

## Resultados locales y comparación

| Modelo | F1 macro local | Precisión macro | Recall macro | Accuracy |
| --- | --- | --- | --- | --- |
| NaiveBayes | 0,66060 | 0,66451 | 0,66450 | 0,69647 |
| RandomForest | 0,64892 | 0,65118 | 0,64839 | 0,70402 |
| XGBoost | 0,64429 | 0,66404 | 0,64718 | 0,72709 |

### Métricas de XGBoost por clase

| Clase | Precisión | Recall | F1 | Soporte |
| --- | --- | --- | --- | --- |
| 0 | 0,74226 | 0,84261 | 0,78926 | 4098 |
| 1 | 0,47641 | 0,26636 | 0,34169 | 1971 |
| 2 | 0,77344 | 0,83256 | 0,80192 | 4121 |

Matriz de confusión (filas reales, columnas predichas; orden 0, 1, 2):

```text
[3453, 287, 358]
[799, 525, 647]
[400, 290, 3431]
```

## Conclusiones

La diferencia local de XGBoost respecto de NaiveBayes fue -0,01631 en F1 macro. Es una comparación observada; no una prueba de significación estadística.

La diferencia local de XGBoost respecto de RandomForest fue -0,00463 en F1 macro. Es una comparación observada; no una prueba de significación estadística.

La clase con menor F1 de XGBoost fue neutra (0,34169). Las métricas por clase permiten verificar los errores sin atribuirles una causa no medida.

XGBoost obtuvo accuracy 0,72709 y recall neutro 0,26636. La accuracy da más peso conjunto a las clases frecuentes negativa y positiva; la métrica principal del TP es F1 macro, que pondera las 3 clases por igual. La elección de mejor modelo se mantiene por F1 macro, no por accuracy.

## Archivos y estado

- Notebook ejecutada: notebooks/TA047R_TP2_GRUPO14_CHP2_ENTREGA.ipynb.
- Submission: submissions/submission_xgboost.csv, con 8.500 filas y encabezado id,label.
- Pipelines joblib finales y de evaluación, mejores pipelines por representación y booster nativo JSON en modelos/.
- Resultados completos de cada grilla y predicciones locales en resultados/.
- Estado de subida: pendiente de confirmación. Puntaje público de Kaggle: pendiente. No se registran fechas de subida por generar el archivo.

Fuentes: enunciado y plantilla de la cátedra, practica_ensambles_boosting.ipynb y APIs instaladas de XGBoost 3.0.5 y scikit-learn 1.7.2. Las tareas por integrante y sus horas se completan con datos reales.
