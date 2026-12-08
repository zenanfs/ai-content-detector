# librerias necesarias para manejar datos, entrenar y calcular metricas
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# se define el modelo base DistilBERT
MODELO_BASE = "distilbert-base-multilingual-cased"
RUTA_DATOS = "data/dataset_limpio.parquet"
CARPETA_SALIDA = "models/detector_v1"

def calcular_metricas(eval_pred):
    # se extraen las predicciones crudas (logits) y las labels 0 y 1
    logits, etiquetas = eval_pred
    # se convierten los logits a predicciones binarias
    predicciones = np.argmax(logits, axis=1)

    # se calcula la accuracy y el equilibrio entre precision y exhaustividad (F1)
    acc = accuracy_score(etiquetas, predicciones)
    f1 = f1_score(etiquetas, predicciones)
    return {"accuracy": acc, "f1": f1}

def entrenar_detector():
    # se carga la tabla limpia
    print("Cargando dataset...")
    df = pd.read_parquet(RUTA_DATOS)

    # se divide los datos en 80% entrenamiento, 20% validacion
    train_df, val_df =  train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    # se convierte las tablas de pandas a formato hugging face datasets
    train_ds = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

    # se descarga el tokenizador (convierte palabras a numeros)
    print(f"Descargando tokenizador y modelo base ({MODELO_BASE})")
    tokenizador = AutoTokenizer.from_pretrained(MODELO_BASE)
    
    # funcion interna para cortar o rellenar cada texto a un max de 128 tokens    
    def preprocess(lotes):
        return tokenizador(lotes["text"], truncation=True, padding="max_length", max_length=128)
    
    # se aplica la funcion de preprocesamiento a todos los textos de entrenamiento y validacion
    train_ds = train_ds.map(preprocess, batched=True)
    val_ds = val_ds.map(preprocess, batched=True)

    # se carga la arquitectura de DistilBERT con una cabeza de clasificacion binaria
    # num_labels=2 indica que vamos a clasificar en dos clases: humano o IA
    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO_BASE, num_labels=2)

    # hiperparametros del entrenamiento para procesador local
    argumentos = TrainingArguments(
        output_dir="./resultados_temp",
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_steps=20,
        use_cpu=True
    )

    # se crea el objeto entrenador que une modelo, argumentos, datos y metricas
    trainer = Trainer(
        model=modelo,
        args=argumentos,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=calcular_metricas
    )

    # se inicia el entrenamiento fine-tuning
    print("Iniciando entrenamiento...")
    trainer.train()

    # evalua el modelo final con el 20% de textos que nunca vio durante el estudio
    print("\nEvaluacion en conjunto de validacion:")
    resultados = trainer.evaluate()
    print(f"Accuracy: {resultados['eval_accuracy']:.4f} | F1-Score  {resultados['eval_f1']:.4f}")

    # se guarda el modelo entrenado y su tokenizador en models/detector_v1
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    trainer.save_model(CARPETA_SALIDA)
    tokenizador.save_pretrained(CARPETA_SALIDA)
    print(f"Modelo y tokenizador guardados en: {CARPETA_SALIDA}")

# se ejecuta el entrenamiento
if __name__ == "__main__":
    entrenar_detector()
