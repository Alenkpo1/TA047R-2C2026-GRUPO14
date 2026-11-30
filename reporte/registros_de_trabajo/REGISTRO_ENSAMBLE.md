# Ensamble híbrido · 14/11/2026

Se combina un mínimo de 3 familias mediante Soft Voting. Se evaluaron 179 proporciones distintas con pesos enteros de 0 a 3. Pesos seleccionados: {'NaiveBayes': 1, 'RandomForest': 1, 'XGBoost': 1, 'RedNeuronal': 3}. Se usa argmax de la suma ponderada de probabilidades alineadas en clases 0, 1, 2. No hay calibración adicional.

## Selección y evaluación

Se clonan los pipelines clásicos con sus parámetros previamente elegidos y se reajustan en cada fold de desarrollo. La GRU reutiliza checkpoints A de esos mismos folds y verifica el vocabulario contra el entrenamiento. La media de F1 macro de 3 folds selecciona pesos: 0,67083; desvío 0,00140. F1 del conjunto OOF combinado: 0,67088. Se incluyen combinaciones uniformes como referencia en cv_Ensamble_pesos.csv.

Los hiperparámetros base y los checkpoints GRU ya fueron seleccionados con esta CV. Por eso el resultado OOF de selección no es CV anidada ni una evaluación independiente. Las reseñas repetidas permanecen en el mismo grupo. No se usan id ni etiquetas del test de Kaggle.

Se evalúan los pesos elegidos una vez con los modelos locales entrenados en desarrollo, sin retocarlos según el holdout. Este holdout ya fue observado: es seguimiento. F1 macro local 0,68767, precisión macro 0,68831, recall macro 0,68796, accuracy 0,73670.

Comparación de F1 macro local:

- NaiveBayes: 0,66060.
- RandomForest: 0,64892.
- XGBoost: 0,64429.
- RedNeuronal: 0,66991.
- Ensamble: 0,68767.

## Reproducción y entrega

CHP4 es una etapa interna. Notebook ejecutada: notebooks/TA047R_TP2_GRUPO14_CHP4_ENTREGA.ipynb. src/ensamble_texto.py implementa inferencia junto con src/red_neuronal_texto.py. El bundle Ensamble_final.joblib incluye los pipelines elegidos y el vocabulario, configuración y pesos GRU; no depende de otros archivos de modelos para predecir.

Los componentes finales ya fueron ajustados con las 51.000 reseñas en etapas previas. No se vuelve a entrenarlos: se guardan junto con los pesos de votación. El tiempo fit_seconds del ensamble mide ensamblado y serialización, no ajuste estadístico. Los tiempos de búsqueda incluyen el ajuste clásico OOF e inferencia GRU, excluyen el entrenamiento previo de la GRU.

Se conservan los 9 pipelines clásicos por fold, checkpoints originales, probabilidades OOF, grilla y resultados locales. El CSV contiene 8.500 predicciones id,label, ordenadas como sample_submission.csv. Subida, fecha y score Kaggle pendientes. No se garantiza mejora pública. Las 5 familias requeridas están implementadas; las horas reales del equipo y puntajes pendientes deben completarse con información real.
