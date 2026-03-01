"""
app.py  –  API de NLP y clasificación con FastAPI
=================================================
Endpoints:
  GET  /                         → Bienvenida
  GET  /wine/info                → Info del dataset Wine
  GET  /wine/predict             → Predicción con RandomForest (parámetros por query)
  GET  /nlp/sentiment            → Análisis de sentimiento (HF pipeline) ⭐ HF
  GET  /nlp/summarize            → Resumen de texto (HF pipeline) ⭐ HF
  GET  /wine/feature-importance  → Importancia de features del modelo

Instalación:
    pip install fastapi uvicorn scikit-learn transformers torch

Ejecución:
    uvicorn app:app --reload

Docs interactiva:
    http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, Query, HTTPException
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np

# ----- Carga y entrenamiento del modelo al inicio -----
wine = load_wine()
X, y = wine.data, wine.target
feature_names = wine.feature_names

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])
pipeline.fit(X, y)

# ----- Lazy loading de pipelines HuggingFace -----
_sentiment_pipeline = None
_summarizer_pipeline = None


def get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        from transformers import pipeline as hf_pipeline
        _sentiment_pipeline = hf_pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
    return _sentiment_pipeline


def get_summarizer_pipeline():
    global _summarizer_pipeline
    if _summarizer_pipeline is None:
        from transformers import pipeline as hf_pipeline
        _summarizer_pipeline = hf_pipeline(
            "text-generation",
            model="sshleifer/tiny-gpt2",
        )
    return _summarizer_pipeline


# ----- App -----
app = FastAPI(
    title="Wine Classifier & NLP API",
    description=(
        "API construida con FastAPI que combina un clasificador de vino "
        "(RandomForest + scikit-learn) con dos pipelines de Hugging Face: "
        "análisis de sentimiento y resumen automático de texto."
    ),
    version="1.0.0",
)


# -----------------------------------------------------------------------
# ENDPOINT 1: Bienvenida
# -----------------------------------------------------------------------
@app.get("/", summary="Bienvenida", tags=["General"])
def root():
    """
    Endpoint raíz. Devuelve un mensaje de bienvenida y los endpoints disponibles.
    """
    return {
        "mensaje": "Bienvenido a la Wine Classifier & NLP API 🍷",
        "endpoints": [
            "GET /wine/info              → Información del dataset Wine",
            "GET /wine/predict           → Predicción de clase de vino",
            "GET /wine/feature-importance→ Importancia de variables",
            "GET /nlp/sentiment          → Análisis de sentimiento (HuggingFace)",
            "GET /nlp/summarize          → Resumen de texto (HuggingFace)",
        ],
        "docs": "http://127.0.0.1:8000/docs",
    }


# -----------------------------------------------------------------------
# ENDPOINT 2: Información del dataset
# -----------------------------------------------------------------------
@app.get("/wine/info", summary="Información del dataset Wine", tags=["Wine"])
def wine_info():
    """
    Devuelve información básica sobre el dataset Wine de scikit-learn:
    número de muestras, clases, features y distribución de clases.
    """
    unique, counts = np.unique(y, return_counts=True)
    return {
        "n_muestras": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "features": list(feature_names),
        "clases": list(wine.target_names),
        "distribucion_clases": {
            wine.target_names[int(c)]: int(n)
            for c, n in zip(unique, counts)
        },
        "descripcion": wine.DESCR[:300] + "...",
    }


# -----------------------------------------------------------------------
# ENDPOINT 3: Predicción de clase de vino
# -----------------------------------------------------------------------
@app.get("/wine/predict", summary="Predice la clase de un vino", tags=["Wine"])
def wine_predict(
    alcohol: float            = Query(..., description="Alcohol (ej. 13.5)"),
    malic_acid: float         = Query(..., description="Ácido málico (ej. 2.0)"),
    ash: float                = Query(..., description="Ceniza (ej. 2.4)"),
    alcalinity_of_ash: float  = Query(..., description="Alcalinidad de ceniza (ej. 20.0)"),
    magnesium: float          = Query(..., description="Magnesio (ej. 100.0)"),
    total_phenols: float      = Query(..., description="Fenoles totales (ej. 2.5)"),
    flavanoids: float         = Query(..., description="Flavanoides (ej. 2.3)"),
    nonflavanoid_phenols: float = Query(..., description="Fenoles no flavanoides (ej. 0.3)"),
    proanthocyanins: float    = Query(..., description="Proantocianinas (ej. 1.5)"),
    color_intensity: float    = Query(..., description="Intensidad de color (ej. 5.0)"),
    hue: float                = Query(..., description="Matiz (ej. 1.0)"),
    od280_od315: float        = Query(..., description="OD280/OD315 (ej. 3.0)"),
    proline: float            = Query(..., description="Prolina (ej. 900.0)"),
):
    """
    Predice la clase de un vino (0, 1 o 2) usando el modelo RandomForest entrenado.
    Proporciona todos los valores de las 13 características del dataset Wine.
    
    **Ejemplo de prueba rápida** (clase 0):
    alcohol=14.23, malic_acid=1.71, ash=2.43, alcalinity_of_ash=15.6,
    magnesium=127, total_phenols=2.8, flavanoids=3.06,
    nonflavanoid_phenols=0.28, proanthocyanins=2.29, color_intensity=5.64,
    hue=1.04, od280_od315=3.92, proline=1065
    """
    features = np.array([[
        alcohol, malic_acid, ash, alcalinity_of_ash, magnesium,
        total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins,
        color_intensity, hue, od280_od315, proline,
    ]])

    pred_class = int(pipeline.predict(features)[0])
    pred_proba = pipeline.predict_proba(features)[0]

    return {
        "clase_predicha": pred_class,
        "nombre_clase": wine.target_names[pred_class],
        "probabilidades": {
            wine.target_names[i]: round(float(p), 4)
            for i, p in enumerate(pred_proba)
        },
    }


# -----------------------------------------------------------------------
# ENDPOINT 4: Importancia de features
# -----------------------------------------------------------------------
@app.get("/wine/feature-importance", summary="Importancia de features del modelo", tags=["Wine"])
def feature_importance():
    """
    Devuelve la importancia de cada feature según el RandomForestClassifier,
    ordenadas de mayor a menor.
    """
    importances = pipeline.named_steps["clf"].feature_importances_
    ranked = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "feature_importance": [
            {"feature": feat, "importance": round(float(imp), 6)}
            for feat, imp in ranked
        ]
    }


# -----------------------------------------------------------------------
# ENDPOINT 5 (HuggingFace ⭐): Análisis de sentimiento
# -----------------------------------------------------------------------
@app.get("/nlp/sentiment", summary="Análisis de sentimiento (HuggingFace)", tags=["NLP - HuggingFace"])
def sentiment_analysis(
    texto: str = Query(
        ...,
        description="Texto en inglés para analizar el sentimiento",
        example="I absolutely love this wine, it has an amazing flavor!",
    )
):
    """
    Analiza el sentimiento de un texto usando el pipeline de HuggingFace
    **distilbert-base-uncased-finetuned-sst-2-english**.

    Devuelve la etiqueta (POSITIVE / NEGATIVE) y la puntuación de confianza.

    ⚠️ La primera llamada puede tardar unos segundos mientras se descarga el modelo.
    """
    if not texto.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    try:
        nlp = get_sentiment_pipeline()
        result = nlp(texto[:512])[0]  # limitar a 512 tokens
        return {
            "texto_entrada": texto,
            "sentimiento": result["label"],
            "confianza": round(result["score"], 4),
            "modelo": "distilbert-base-uncased-finetuned-sst-2-english",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en el pipeline HF: {str(e)}")


# -----------------------------------------------------------------------
# ENDPOINT 6 (HuggingFace ⭐): Resumen de texto
# -----------------------------------------------------------------------
@app.get("/nlp/summarize", summary="Resumen automático de texto (HuggingFace)", tags=["NLP - HuggingFace"])
def summarize_text(
    texto: str = Query(
        ...,
        description="Texto en inglés sobre el que continuar/resumir",
        example="Wine is an alcoholic drink made from fermented grapes. Different varieties of grapes",
    ),
    max_new_tokens: int = Query(60, description="Número máximo de tokens nuevos a generar"),
):
    """
    Genera texto a partir de un prompt usando el pipeline de HuggingFace
    **sshleifer/tiny-gpt2** (text-generation).

    ⚠️ La primera llamada puede tardar unos segundos mientras se descarga el modelo.
    """
    if not texto.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    try:
        generator = get_summarizer_pipeline()
        result = generator(
            texto[:200],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=50256,
        )[0]
        return {
            "texto_entrada": texto,
            "texto_generado": result["generated_text"],
            "modelo": "sshleifer/tiny-gpt2",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en el pipeline HF: {str(e)}")
