# se importa herramientas para descargar datasets de hugging face
from datasets import load_dataset
import pandas as pd
import os

# carpeta donde se guardaran datos limpios
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def preparar_datos(muestras_por_clase: int = 2500):
    # dataset publico 'human-vs-machine' desde hugging face
    # 0 = humano, 1 = IA
    url_parquet = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/refs%2Fconvert%2Fparquet/all/train/0000.parquet"
    print("Descargando dataset desde Hugging Face...")
    dataset = load_dataset("parquet", data_files=url_parquet, split="train")

    # listas para separar humanos e ia
    textos_humanos = []
    textos_ia = []
    
    # recorrido de cada registro del dataset
    for fila in dataset:
        respuestas_h = fila["human_answers"]
        if isinstance(respuestas_h, str):
            respuestas_h = [respuestas_h]
            
        for r_h in respuestas_h:
            if r_h and len(str(r_h).strip()) < 50:
                textos_humanos.append({"text": str(r_h).strip(), "label": 0})
                
        respuestas_ia = fila["chatgpt_answers"]
        if isinstance(respuestas_ia, str):
            respuestas_ia = [respuestas_ia]
            
        for r_ia in respuestas_ia:
            if r_ia and len(str(r_ia).strip()) > 50:
                textos_ia.append({"text": str(r_ia).strip(), "label": 1})

    # se convierten ambas listas en tablas de pandas y toma una muestra equilibrada
    df_humano_total = pd.DataFrame(textos_humanos).drop_duplicates(subset=["text"])
    df_ia_total = pd.DataFrame(textos_ia).drop_duplicates(subset=["text"])
    print(f"Encontrados: {len(df_humano_total)} textos humanos y {len(df_ia_total)} textos de IA.")

    # se calcula el limite seguro para que ambos grupos tengan el mismo tamanio sin dar error
    n_seguro = min(muestras_por_clase, len(df_humano_total), len(df_ia_total))

    # toma la muestra equilibrada de cada clase
    df_humano = df_humano_total.sample(n=n_seguro, random_state=42)
    df_ia = df_ia_total.sample(n=n_seguro, random_state=42)

    # se unen ambos, mezclando filas aleatoriamente y reinicia el indice
    df_final = pd.concat([df_humano, df_ia]).sample(frac=1, random_state=42).reset_index(drop=True)

    # se guarda el resultado en formato .parquet dentro de data/
    ruta_salida = os.path.join(DATA_DIR, "dataset_limpio.parquet")
    df_final.to_parquet(ruta_salida, index=False)
    print(f"Listo: {len(df_final)} textos guardados en {ruta_salida}")

# ejecucion de la funcion 
if __name__ == "__main__":
    preparar_datos()