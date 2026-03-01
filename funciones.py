"""
funciones.py
Modulo con funciones reutilizables para el pipeline de clasificacion
del dataset Wine con scikit-learn y MLflow.
Modelos disponibles: RandomForestClassifier y LogisticRegression
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# 1. CARGA Y EXPLORACION
# ---------------------------------------------------------------------------

def cargar_datos():
    """Carga el dataset Wine de scikit-learn y devuelve X, y y el objeto dataset."""
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name="target")
    return X, y, wine


def explorar_datos(X: pd.DataFrame, y: pd.Series) -> dict:
    """Muestra y devuelve estadisticas basicas del dataset."""
    info = {
        "shape": X.shape,
        "descripcion": X.describe(),
        "distribucion_clases": y.value_counts().to_dict(),
        "nulos": X.isnull().sum().to_dict(),
    }
    print("=" * 60)
    print(f"Filas: {info['shape'][0]} | Columnas: {info['shape'][1]}")
    print(f"\nDistribucion de clases:\n{y.value_counts()}")
    print(f"\nValores nulos:\n{X.isnull().sum()}")
    print(f"\nEstadisticas:\n{X.describe().round(2)}")
    print("=" * 60)
    return info


# ---------------------------------------------------------------------------
# 2. PREPROCESAMIENTO
# ---------------------------------------------------------------------------

def preprocesar_datos(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Divide los datos en train/test con stratify."""
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train: {x_train.shape[0]} muestras | Test: {x_test.shape[0]} muestras")
    return x_train, x_test, y_train, y_test


# ---------------------------------------------------------------------------
# 3. MODELO 1: RandomForest
# ---------------------------------------------------------------------------

def crear_pipeline_rf(n_estimators: int = 100, max_depth: int = None, random_state: int = 42) -> Pipeline:
    """
    Crea un Pipeline con StandardScaler + RandomForestClassifier.

    Parameters
    ----------
    n_estimators : Numero de arboles
    max_depth    : Profundidad maxima (None = sin limite)
    random_state : Semilla aleatoria
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=random_state,
        )),
    ])


# ---------------------------------------------------------------------------
# 4. MODELO 2: LogisticRegression
# ---------------------------------------------------------------------------

def crear_pipeline_lr(max_iter: int = 1000, random_state: int = 42) -> Pipeline:
    """
    Crea un Pipeline con StandardScaler + LogisticRegression.

    Parameters
    ----------
    max_iter     : Numero maximo de iteraciones del solver
    random_state : Semilla aleatoria
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=max_iter,
            class_weight="balanced",
            random_state=random_state,
        )),
    ])


# ---------------------------------------------------------------------------
# 5. ENTRENAMIENTO GENERICO
# ---------------------------------------------------------------------------

def entrenar_modelo(pipeline: Pipeline, x_train, y_train) -> Pipeline:
    """Entrena el pipeline y lo devuelve ajustado."""
    pipeline.fit(x_train, y_train)
    print("Modelo entrenado correctamente.")
    return pipeline


# ---------------------------------------------------------------------------
# 6. EVALUACION
# ---------------------------------------------------------------------------

def evaluar_modelo(pipeline: Pipeline, x_train, y_train, x_test, y_test) -> dict:
    """Calcula metricas de evaluacion en train y test."""
    y_pred_train = pipeline.predict(x_train)
    y_pred_test  = pipeline.predict(x_test)

    metricas = {
        "accuracy_train": accuracy_score(y_train, y_pred_train),
        "accuracy_test":  accuracy_score(y_test,  y_pred_test),
        "precision":      precision_score(y_test, y_pred_test, average="weighted"),
        "recall":         recall_score(y_test,    y_pred_test, average="weighted"),
        "f1":             f1_score(y_test,         y_pred_test, average="weighted"),
        "report":         classification_report(y_test, y_pred_test),
        "confusion_matrix": confusion_matrix(y_test, y_pred_test),
    }

    print("\n--- Metricas de Evaluacion ---")
    print(f"Accuracy  Train : {metricas['accuracy_train']:.4f}")
    print(f"Accuracy  Test  : {metricas['accuracy_test']:.4f}")
    print(f"Precision Test  : {metricas['precision']:.4f}")
    print(f"Recall    Test  : {metricas['recall']:.4f}")
    print(f"F1-Score  Test  : {metricas['f1']:.4f}")
    print(f"\nReporte completo:\n{metricas['report']}")
    print(f"Matriz de confusion:\n{metricas['confusion_matrix']}")
    return metricas


# ---------------------------------------------------------------------------
# 7. REGISTRO EN MLFLOW
# ---------------------------------------------------------------------------

def registrar_en_mlflow(
    pipeline: Pipeline,
    metricas: dict,
    params: dict,
    experiment_name: str = "RandomForestClassifier-Wine",
    run_name: str = "run-default",
    tracking_uri: str = "sqlite:///mlflow.db",
    artifact_path: str = None,
):
    """
    Registra parametros, metricas y el modelo en MLflow.

    Parameters
    ----------
    pipeline        : Pipeline entrenado
    metricas        : Dict devuelto por evaluar_modelo()
    params          : Dict de hiperparametros a loguear  {nombre: valor}
    experiment_name : Nombre del experimento MLflow
    run_name        : Nombre del run
    tracking_uri    : URI del servidor de tracking
    artifact_path   : Ruta a artefacto adicional (ej. PNG de matriz de confusion)
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        for key, value in params.items():
            mlflow.log_param(key, value)

        mlflow.log_metric("accuracy_train", metricas["accuracy_train"])
        mlflow.log_metric("accuracy_test",  metricas["accuracy_test"])
        mlflow.log_metric("precision",      metricas["precision"])
        mlflow.log_metric("recall",         metricas["recall"])
        mlflow.log_metric("f1",             metricas["f1"])

        if artifact_path:
            mlflow.log_artifact(artifact_path)

        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        run_id = mlflow.active_run().info.run_id
        print(f"Run registrado. Run ID: {run_id}")

    return run_id
