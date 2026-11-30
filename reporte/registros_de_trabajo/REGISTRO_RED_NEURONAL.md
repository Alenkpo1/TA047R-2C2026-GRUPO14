# Registro de red neuronal del 09 de noviembre de 2026

Se agrega una red neuronal recurrente en PyTorch a la versión principal del TP2. CSV: submission_red_neuronal.csv. Estado: generado, subida y puntaje de Kaggle pendientes.

## Relación con las clases y arquitectura

Redes recurrentes.pptx presenta análisis de sentimientos como secuencia a una etiqueta (diapositiva 8), GRU (24 y 25) y embeddings (46 a 53). Introducción a las redes de aprendizaje profundo.pptx también presenta clasificación de texto (7) y recurrentes para sentimiento (43). La implementación usa esos contenidos.

Arquitectura: vocabulario de hasta 20.000 tokens y frecuencia mínima 2, Embedding de 64 dimensiones, GRU de 1 capa, último estado válido, Dropout y Linear con 3 logits. Los embeddings se entrenan desde cero. Se usa Softmax para probabilidades en inferencia y CrossEntropyLoss sobre logits para entrenar.

Se preservan acentos, minúsculas, negaciones y orden de los tokens; no se usa id. PAD=0, UNK=1 y máximo 96 tokens. El vocabulario se aprende dentro del entrenamiento de cada fold. Las secuencias empaquetadas evitan procesar PAD. El 1,79% de las reseñas de desarrollo excede 96 tokens; se informa esta pérdida de información.

Se elige GRU porque la consigna exige una red Keras/TensorFlow/PyTorch y el material la vincula directamente a secuencias de texto. La recomendación de BETO no se presenta como una obligación ni como un modelo entrenado. No se usan GAN ni deepfakes en esta clasificación.

## Búsqueda y evaluación

Configuración A: GRU 64, Dropout 0,3, learning_rate 0,002. Configuración B: GRU 96, Dropout 0,4, learning_rate 0,001. Ambas: Embedding 64, lotes 256, Adam, weight_decay 0,0001, pesos de pérdida 1:2:1 y clipping de gradiente a norma 1. Máximo 6 épocas, early stopping por F1 macro con paciencia 2 y restauración del mejor estado.

Se usan los mismos 3 folds por grupos sobre 40.810 reseñas de desarrollo. Son 6 entrenamientos CV. El vocabulario se ajusta por fold. Las métricas son sin pesos. La media de los mejores F1 de validación elige la configuración; la mediana de sus mejores épocas fija la duración de los reajustes. La CV también selecciona checkpoint y no es una evaluación independiente.

| Configuración | F1 CV medio | Desvío entre folds | Mejores épocas | Tiempo por épocas CV en s |
| --- | --- | --- | --- | --- |
| A | 0,65176 | 0,00226 | [6, 6, 6] | 78.0 |
| B | 0,63532 | 0,00168 | [6, 6, 6] | 97.9 |

Selección: configuración A, 64 unidades GRU, 6 épocas de reajuste. Dentro de este presupuesto se comparan configuraciones completas; no se atribuye la diferencia a la dimensión oculta solamente.

El test local de 10.190 filas no se usó para elegir parámetros ni early stopping. Ya fue observado en etapas anteriores; su comparación se considera seguimiento, no una prueba independiente nueva. Se reajustó una red en desarrollo, se la evaluó una vez y se guardó por separado. Después se entrenó otra red con las 51.000 reseñas para el CSV final.

## Resultados

| Modelo principal | F1 macro local | Precisión macro | Recall macro | Accuracy | Kaggle informado |
| --- | --- | --- | --- | --- | --- |
| NaiveBayes | 0,66060 | 0,66451 | 0,66450 | 0,69647 | 0,65792 |
| RandomForest | 0,64892 | 0,65118 | 0,64839 | 0,70402 | 0,63999 |
| XGBoost | 0,64429 | 0,66404 | 0,64718 | 0,72709 | 0,67300 |
| RedNeuronal | 0,66991 | 0,67233 | 0,67109 | 0,71531 | Pendiente |

### Resultados de la red por clase

| Clase | Precisión | Recall | F1 | Soporte |
| --- | --- | --- | --- | --- |
| 0 | 0,78181 | 0,79478 | 0,78824 | 4098 |
| 1 | 0,38944 | 0,46017 | 0,42186 | 1971 |
| 2 | 0,84574 | 0,75831 | 0,79964 | 4121 |

Matriz de confusión, filas reales y columnas predichas, orden 0, 1, 2:

```text
[3257, 683, 158]
[652, 907, 412]
[257, 739, 3125]
```

## Conclusiones y límites

Diferencia de F1 macro local frente a NaiveBayes: 0,00932.

Diferencia de F1 macro local frente a RandomForest: 0,02100.

Diferencia de F1 macro local frente a XGBoost: 0,02563.

La comparación usa pipelines y representaciones diferentes. No demuestra una ventaja intrínseca de la GRU ni un efecto causal aislado del embedding. Persisten errores en la clase neutra. El resultado público de la red se conocerá al subir el CSV; no se lo sustituye por el resultado local.

Las 6 mejores épocas de los folds llegaron al límite de esta búsqueda; probar más épocas con validación podría ser otro experimento, sin una mejora garantizada. Otras alternativas son más dimensiones, otras longitudes o transformers. El ensamble híbrido de 3 modelos sigue pendiente.

## Reproducibilidad y archivos

Notebook ejecutada: notebooks/TA047R_TP2_GRUPO14_CHP3_ENTREGA.ipynb. Implementación: src/red_neuronal_texto.py. Los bundles joblib guardan vocabulario, configuración y todos los pesos como arrays NumPy. Se conserva además state_dict en .pt. Para predecir desde texto debe usarse el bundle completo y predict_bundle del módulo.

resultados/cv_RedNeuronal_folds.csv e historia_RedNeuronal.csv guardan cada fold y época. Se conservan 6 checkpoints CV, la red de evaluación local y la final. Las salidas de la notebook durante reajustes sin validación muestran val_f1 nan: significa que no se calcula esa métrica durante esos reajustes, no un resultado inválido de evaluación. Las métricas finales son finitas y se verifican al recargar los bundles.

Los tiempos de la red incluyen épocas y validación, pero excluyen preparación del vocabulario y codificación. No son un benchmark uniforme frente a los otros modelos. Se utilizó CPU con 4 hilos; la GPU tenía poca memoria libre. Versiones: PyTorch 2.8.0, NumPy 2.2.6, pandas 3.0.1, scikit-learn 1.7.2.

Puntajes de Kaggle: NB 0,65792 y RF 0,63999 informados el 01/11/2026; XGBoost 0,67300 informado el 09/11/2026, sin fecha de subida conocida ni verificación directa. No se asigna ese puntaje a la variante de la compañera. Las tareas y horas por integrante siguen pendientes de información real.
