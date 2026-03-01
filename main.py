"""
main.py
Script principal para entrenar y registrar modelos sobre el dataset Wine.

Uso:
    python main.py --modelo random_forest --n_estimators 200
    python main.py --modelo logistic_regression --max_iter 500
    python main.py --modelo random_forest --test_size 0.3 --run_name mi-run
"""

import argparse
from funciones import (
    cargar_datos,
    explorar_datos,
    preprocesar_datos,
    crear_pipeline_rf,
    crear_pipeline_lr,
    entrenar_modelo,
    evaluar_modelo,
    registrar_en_mlflow,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrena un modelo de clasificacion sobre el dataset Wine y registra metricas en MLflow."
    )

    # ── Argumento principal: eleccion de modelo ──────────────────────────────
    parser.add_argument(
        "--modelo",
        type=str,
        choices=["random_forest", "logistic_regression"],
        default="random_forest",
        help="Modelo a entrenar: random_forest o logistic_regression (default: random_forest)",
    )

    # ── Hiperparametros RandomForest ─────────────────────────────────────────
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=100,
        help="[RandomForest] Numero de arboles (default: 100)",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="[RandomForest] Profundidad maxima de los arboles (default: None)",
    )

    # ── Hiperparametros LogisticRegression ───────────────────────────────────
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="[LogisticRegression] Numero maximo de iteraciones (default: 1000)",
    )

    # ── Argumentos comunes ───────────────────────────────────────────────────
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Proporcion del conjunto de test entre 0 y 1 (default: 0.2)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Nombre del run en MLflow (default: KC-BD16-<modelo>)",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="RandomForestClassifier-Wine",
        help="Nombre del experimento en MLflow (default: RandomForestClassifier-Wine)",
    )
    parser.add_argument(
        "--tracking_uri",
        type=str,
        default="sqlite:///mlflow.db",
        help="URI de tracking de MLflow (default: sqlite:///mlflow.db)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Nombre del run por defecto si no se especifica
    if args.run_name is None:
        args.run_name = f"KC-BD16-{'RandomForest' if args.modelo == 'random_forest' else 'LogisticRegression'}"

    print("\n========== CONFIGURACION ==========")
    print(f"  modelo         : {args.modelo}")
    print(f"  test_size      : {args.test_size}")
    print(f"  random_state   : {args.random_state}")
    print(f"  run_name       : {args.run_name}")
    print(f"  experiment     : {args.experiment_name}")
    if args.modelo == "random_forest":
        print(f"  n_estimators   : {args.n_estimators}")
        print(f"  max_depth      : {args.max_depth}")
    else:
        print(f"  max_iter       : {args.max_iter}")
    print("====================================\n")

    # 1. Cargar datos
    X, y, wine = cargar_datos()

    # 2. Exploracion
    explorar_datos(X, y)

    # 3. Preprocesamiento
    x_train, x_test, y_train, y_test = preprocesar_datos(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    # 4. Crear pipeline segun el modelo elegido
    if args.modelo == "random_forest":
        pipeline = crear_pipeline_rf(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
        )
        params = {
            "model":         "RandomForestClassifier",
            "n_estimators":  args.n_estimators,
            "max_depth":     args.max_depth if args.max_depth is not None else "None",
            "class_weight":  "balanced",
            "random_state":  args.random_state,
            "test_size":     args.test_size,
        }
    else:
        pipeline = crear_pipeline_lr(
            max_iter=args.max_iter,
            random_state=args.random_state,
        )
        params = {
            "model":         "LogisticRegression",
            "max_iter":      args.max_iter,
            "class_weight":  "balanced",
            "random_state":  args.random_state,
            "test_size":     args.test_size,
        }

    # 5. Entrenar
    pipeline = entrenar_modelo(pipeline, x_train, y_train)

    # 6. Evaluar
    metricas = evaluar_modelo(pipeline, x_train, y_train, x_test, y_test)

    # 7. Registrar en MLflow
    registrar_en_mlflow(
        pipeline=pipeline,
        metricas=metricas,
        params=params,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        tracking_uri=args.tracking_uri,
    )

    print("\nProceso completado con exito.")
    print(f"Ejecuta: mlflow ui --backend-store-uri {args.tracking_uri} --port 5000")


if __name__ == "__main__":
    main()
