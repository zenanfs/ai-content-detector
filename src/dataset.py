# se importa herramientas para descargar datasets de hugging face
from datasets import load_dataset
import pandas as pd
import os

# carpeta donde se guardaran datos limpios
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def extraer_ingles(muestras: int = 790) -> pd.DataFrame:
    # se carga el archivo parquet de HC# en ingles
    url_parquet = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/refs%2Fconvert%2Fparquet/all/train/0000.parquet"
    print("1/2 Procesando textos en ingles HC3...")
    dataset = load_dataset("parquet", data_files=url_parquet, split="train")
    print("Cargados datos HC3...")

    humanos, ia = [], []
    for fila in dataset:
        resp_h = [fila["human_answers"]] if isinstance(fila["human_answers"], str) else fila["human_answers"]
        for r in resp_h:
            if r and len(str(r).strip()) > 60:
                humanos.append({"text": str(r).strip(), "label": 0, "lang": "en"})
    
        resp_ia = [fila["chatgpt_answers"]] if isinstance(fila["chatgpt_answers"], str) else fila["chatgpt_answers"]
        for r in resp_ia:
            if r and len(str(r).strip()) > 60:
                ia.append({"text": str(r).strip(), "label": 1, "lang": "en"})

    df_h = pd.DataFrame(humanos).drop_duplicates(subset=["text"])
    df_ia = pd.DataFrame(ia).drop_duplicates(subset=["text"])
    n = min(muestras, len(df_h), len(df_ia))
    return pd.concat([df_h.sample(n=n, random_state=42), df_ia.sample(n=n, random_state=42)])

def extraer_espaniol(muestras: int = 790) -> pd.DataFrame:
    # se descarga en modo streaming textos humanos de wikipedia en espaniol
    print("2/2 Descargando mestra en Espaniol (Wikipedia + Alpaca-ES en streaming)...")
    ds_humano_es = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)

    humanos_es = []
    for fila in ds_humano_es:
        # se toma el primer parrafo largo de articulo enciclopedico humano
        parrafos = [p.strip() for p in fila["text"].split("\n") if len(p.strip()) > 100]
        if parrafos:
            humanos_es.append({"text": parrafos[0][:800], "label": 0, "lang": "es"})
        if len(humanos_es) >= muestras * 2:
            break

    ds_ia_es = load_dataset("bertin-project/alpaca-spanish", split="train", streaming=True)
    ia_es = []
    for fila in ds_ia_es:
        respuesta = str(fila.get("output", "")).strip()
        if len(respuesta) > 100:
            ia_es.append({"text": respuesta[:800], "label": 1, "lang": "es"})
        if len(ia_es) >= muestras * 2:
            break

    df_h = pd.DataFrame(humanos_es).drop_duplicates(subset=["text"]).sample(n=muestras, random_state=42)
    df_ia = pd.DataFrame(ia_es).drop_duplicates(subset=["text"]).sample(n=muestras, random_state=42)
    return pd.concat([df_h, df_ia])


def preparar_datos():
    # se combinan los datos equilibrados en ingles y espaniol, los mezcla y guarda el archivo final
    df_en = extraer_ingles(muestras=790)
    df_es = extraer_espaniol(muestras=790)

    df_final = pd.concat([df_en, df_es]).sample(frac=1, random_state=42).reset_index(drop=True)
    ruta_salida = os.path.join(DATA_DIR, "dataset_limpio.parquet")
    df_final.to_parquet(ruta_salida, index=False)
    print(f"Listo: {len(df_final)} textos bilingues guardados en {ruta_salida}")
    print(df_final.groupby(["lang", "label"]).size())


# ejecucion de la funcion 
if __name__ == "__main__":
    preparar_datos()
