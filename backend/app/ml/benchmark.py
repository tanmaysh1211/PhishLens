

import os
import time
import logging
from typing import Dict, Any, Tuple

import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from backend.app.ml.dataset import prepare_dataset
from backend.app.ml.classical.pipeline import ClassicalModelWrapper
from backend.app.core.config import settings


# --------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("phishing_benchmark")


# --------------------------------------------------
# MLFLOW CONFIGURATION
# --------------------------------------------------

mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

mlflow.set_experiment(
    "Phishing_Detection_Classifier_Benchmark"
)


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

CLASSICAL_MODELS = [
    "logistic_regression",
    "svm",
    "random_forest",
    "xgboost"
]

RANDOM_STATE = 42

os.makedirs("experiments", exist_ok=True)


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(
    y_true,
    y_pred,
    probabilities
) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Positive class:
        1 = Spam
        0 = Ham
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probabilities = np.asarray(probabilities)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    # ROC-AUC requires probability scores for the positive class.
    if probabilities.ndim == 2:
        positive_probabilities = probabilities[:, 1]
    else:
        positive_probabilities = probabilities

    roc_auc = roc_auc_score(
        y_true,
        positive_probabilities
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc)
    }


# --------------------------------------------------
# INFERENCE LATENCY
# --------------------------------------------------

def measure_inference_latency(
    wrapper,
    texts,
    batch_size: int = 100,
    repetitions: int = 5
) -> float:
    """
    Measure average inference latency per sample in milliseconds.

    Includes the model's prediction pipeline, such as text
    preprocessing and vectorization for classical models.
    """

    if len(texts) == 0:
        raise ValueError("Cannot measure latency on an empty dataset.")

    sample_batch = texts[:min(batch_size, len(texts))]

    # Warm-up: avoids measuring only first-call initialization.
    wrapper.predict(sample_batch)

    total_time = 0.0
    total_samples = 0

    for _ in range(repetitions):
        start_time = time.perf_counter()

        wrapper.predict(sample_batch)

        elapsed = time.perf_counter() - start_time

        total_time += elapsed
        total_samples += len(sample_batch)

    latency_ms = (
        total_time / total_samples
    ) * 1000.0

    return float(latency_ms)


# --------------------------------------------------
# MLFLOW METRIC LOGGING
# --------------------------------------------------

def log_metrics(
    metrics: Dict[str, float],
    prefix: str = ""
):
    """Log metrics to the active MLflow run."""

    for metric_name, metric_value in metrics.items():

        mlflow.log_metric(
            f"{prefix}{metric_name}",
            float(metric_value)
        )


# --------------------------------------------------
# CLASSICAL MODEL BENCHMARKING
# --------------------------------------------------

def benchmark_classical_models(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Train and evaluate all classical ML models.

    Model selection is performed using validation F1.
    The test set is reserved for final evaluation.
    """

    classical_results = {}

    for model_name in CLASSICAL_MODELS:

        logger.info("=" * 70)
        logger.info(f"Training model: {model_name}")
        logger.info("=" * 70)

        with mlflow.start_run(
            run_name=f"Classical_{model_name}"
        ):

            mlflow.log_param(
                "model_type",
                model_name
            )

            mlflow.log_param(
                "training_samples",
                len(X_train)
            )

            mlflow.log_param(
                "validation_samples",
                len(X_val)
            )

            mlflow.log_param(
                "test_samples",
                len(X_test)
            )

            # --------------------------------------
            # 1. TRAIN MODEL
            # --------------------------------------

            wrapper = ClassicalModelWrapper(model_name)

            start_time = time.perf_counter()

            wrapper.train(
                X_train,
                y_train
            )

            train_time = (
                time.perf_counter() - start_time
            )

            # --------------------------------------
            # 2. VALIDATION EVALUATION
            # --------------------------------------

            val_predictions = wrapper.predict(X_val)

            val_probabilities = wrapper.predict_proba(X_val)

            validation_metrics = calculate_metrics(
                y_val,
                val_predictions,
                val_probabilities
            )

            logger.info(
                f"{model_name} validation metrics: "
                f"{validation_metrics}"
            )

            # --------------------------------------
            # 3. TEST EVALUATION
            # --------------------------------------

            test_predictions = wrapper.predict(X_test)

            test_probabilities = wrapper.predict_proba(X_test)

            test_metrics = calculate_metrics(
                y_test,
                test_predictions,
                test_probabilities
            )

            # --------------------------------------
            # 4. INFERENCE LATENCY
            # --------------------------------------

            inference_latency = measure_inference_latency(
                wrapper,
                X_test
            )

            # --------------------------------------
            # 5. ADD TIMING INFORMATION
            # --------------------------------------

            test_metrics["train_time_sec"] = float(train_time)

            test_metrics["inference_time_ms"] = float(
                inference_latency
            )

            # --------------------------------------
            # 6. LOG METRICS TO MLFLOW
            # --------------------------------------

            log_metrics(
                validation_metrics,
                prefix="validation_"
            )

            log_metrics(
                test_metrics,
                prefix="test_"
            )

            # --------------------------------------
            # 7. STORE RESULTS
            # --------------------------------------

            classical_results[model_name] = {
                "wrapper": wrapper,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics
            }

            logger.info(
                f"{model_name} test metrics: {test_metrics}"
            )

    # --------------------------------------------------
    # SELECT BEST MODEL USING VALIDATION F1
    # --------------------------------------------------

    best_model_name = max(
        classical_results,
        key=lambda name: (
            classical_results[name]["validation_metrics"]["f1"],
            classical_results[name]["validation_metrics"]["roc_auc"]
        )
    )

    best_model = classical_results[best_model_name]["wrapper"]

    best_validation_f1 = classical_results[
        best_model_name
    ]["validation_metrics"]["f1"]

    logger.info("=" * 70)
    logger.info("BEST CLASSICAL MODEL SELECTED")
    logger.info(f"Model: {best_model_name}")
    logger.info(f"Validation F1: {best_validation_f1:.4f}")
    logger.info("=" * 70)

    # Save the model selected using validation performance.
    best_model.save("best_model.pkl")

    logger.info(
        f"Best model saved successfully: {best_model_name}"
    )

    # --------------------------------------------------
    # BUILD CLASSICAL RESULTS TABLE
    # --------------------------------------------------

    summary_data = []

    for model_name, result in classical_results.items():

        val_metrics = result["validation_metrics"]
        test_metrics = result["test_metrics"]

        summary_data.append({
            "Model": model_name,

            "Validation Accuracy": val_metrics["accuracy"],
            "Validation Precision": val_metrics["precision"],
            "Validation Recall": val_metrics["recall"],
            "Validation F1": val_metrics["f1"],
            "Validation ROC-AUC": val_metrics["roc_auc"],

            "Test Accuracy": test_metrics["accuracy"],
            "Test Precision": test_metrics["precision"],
            "Test Recall": test_metrics["recall"],
            "Test F1": test_metrics["f1"],
            "Test ROC-AUC": test_metrics["roc_auc"],

            "Train Time (s)": test_metrics["train_time_sec"],
            "Inference Time (ms)": test_metrics["inference_time_ms"]
        })

    summary_df = pd.DataFrame(summary_data)

    return classical_results, summary_df


# --------------------------------------------------
# OPTIONAL DISTILBERT BENCHMARK
# --------------------------------------------------

def benchmark_distilbert(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    epochs: int = 1
) -> Dict[str, float]:
    """
    Fine-tune and evaluate DistilBERT.

    This function runs only when explicitly enabled.
    CPU training can be significantly slower than classical ML.
    """

    # Import only when DistilBERT is requested.
    import torch

    from backend.app.ml.distilbert.pipeline import DistilBERTPipeline

    logger.info("Starting DistilBERT fine-tuning...")

    bert_wrapper = DistilBERTPipeline(
        save_dir="./bert_model"
    )

    with mlflow.start_run(
        run_name="Transformer_DistilBERT"
    ):

        mlflow.log_param(
            "model_type",
            "distilbert"
        )

        mlflow.log_param(
            "epochs",
            epochs
        )

        mlflow.log_param(
            "batch_size",
            8
        )

        # --------------------------------------
        # 1. TRAIN
        # --------------------------------------

        start_time = time.perf_counter()

        bert_wrapper.train(
            train_texts=X_train,
            train_labels=y_train,
            val_texts=X_val,
            val_labels=y_val,
            epochs=epochs,
            batch_size=8,
            lr=2e-5
        )

        train_time = (
            time.perf_counter() - start_time
        )

        # --------------------------------------
        # 2. VALIDATION METRICS
        # --------------------------------------

        val_probabilities = bert_wrapper.predict_proba(X_val)

        val_predictions = np.argmax(
            val_probabilities,
            axis=1
        )

        validation_metrics = calculate_metrics(
            y_val,
            val_predictions,
            val_probabilities
        )

        # --------------------------------------
        # 3. TEST METRICS
        # --------------------------------------

        test_probabilities = bert_wrapper.predict_proba(X_test)

        test_predictions = np.argmax(
            test_probabilities,
            axis=1
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions,
            test_probabilities
        )

        # --------------------------------------
        # 4. INFERENCE LATENCY
        # --------------------------------------

        device = bert_wrapper.device

        bert_wrapper.model.eval()

        # Warm-up
        warmup_texts = X_test[:min(10, len(X_test))]

        with torch.inference_mode():
            bert_wrapper.predict_proba(warmup_texts)

        total_time = 0.0
        total_samples = 0

        batch_size = min(32, len(X_test))

        with torch.inference_mode():

            for start in range(0, len(X_test), batch_size):

                batch_texts = X_test[
                    start:start + batch_size
                ]

                batch_start = time.perf_counter()

                bert_wrapper.predict_proba(batch_texts)

                total_time += (
                    time.perf_counter() - batch_start
                )

                total_samples += len(batch_texts)

        inference_latency = (
            total_time / total_samples
        ) * 1000.0

        test_metrics["train_time_sec"] = float(train_time)

        test_metrics["inference_time_ms"] = float(
            inference_latency
        )

        # --------------------------------------
        # 5. LOG RESULTS
        # --------------------------------------

        log_metrics(
            validation_metrics,
            prefix="validation_"
        )

        log_metrics(
            test_metrics,
            prefix="test_"
        )

        logger.info(
            f"DistilBERT validation metrics: {validation_metrics}"
        )

        logger.info(
            f"DistilBERT test metrics: {test_metrics}"
        )

    return {
        "Model": "DistilBERT",

        "Validation Accuracy": validation_metrics["accuracy"],
        "Validation Precision": validation_metrics["precision"],
        "Validation Recall": validation_metrics["recall"],
        "Validation F1": validation_metrics["f1"],
        "Validation ROC-AUC": validation_metrics["roc_auc"],

        "Test Accuracy": test_metrics["accuracy"],
        "Test Precision": test_metrics["precision"],
        "Test Recall": test_metrics["recall"],
        "Test F1": test_metrics["f1"],
        "Test ROC-AUC": test_metrics["roc_auc"],

        "Train Time (s)": test_metrics["train_time_sec"],
        "Inference Time (ms)": test_metrics["inference_time_ms"]
    }


# --------------------------------------------------
# CHART GENERATION
# --------------------------------------------------

def generate_charts(df: pd.DataFrame):
    """
    Generate model comparison and inference latency charts.
    Uses Matplotlib only.
    """

    os.makedirs("experiments", exist_ok=True)

    if df.empty:
        logger.warning("No benchmark results available for charting.")
        return

    # --------------------------------------
    # 1. TEST PERFORMANCE COMPARISON
    # --------------------------------------

    metrics = [
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test F1",
        "Test ROC-AUC"
    ]

    models = df["Model"].tolist()

    x = np.arange(len(metrics))

    width = 0.8 / len(models)

    plt.figure(figsize=(13, 6))

    for i, model in enumerate(models):

        values = df.loc[
            df["Model"] == model,
            metrics
        ].iloc[0].values

        plt.bar(
            x + i * width,
            values,
            width,
            label=model
        )

    plt.xticks(
        x + width * (len(models) - 1) / 2,
        metrics,
        rotation=10
    )

    plt.ylabel("Score")

    plt.title(
        "PhishLens - Test Set Model Performance"
    )

    plt.ylim(0, 1.05)

    plt.legend(loc="best")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "experiments/model_comparison_metrics.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------
    # 2. INFERENCE LATENCY COMPARISON
    # --------------------------------------

    plt.figure(figsize=(10, 5))

    plt.bar(
        df["Model"],
        df["Inference Time (ms)"]
    )

    plt.ylabel("Milliseconds per sample")

    plt.title(
        "PhishLens - Inference Latency Comparison"
    )

    plt.xticks(rotation=15)

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "experiments/model_latency_comparison.png",
        dpi=150
    )

    plt.close()

    logger.info("Benchmark charts saved successfully.")


# --------------------------------------------------
# MAIN BENCHMARK FUNCTION
# --------------------------------------------------

def run_benchmarks(
    data_path: str = "spam.csv",
    run_distilbert: bool = False,
    epochs: int = 1
):
    """
    Complete benchmarking workflow.

    Default:
        Runs Logistic Regression, SVM, Random Forest and XGBoost.

    Optional:
        Set run_distilbert=True to fine-tune DistilBERT.
    """

    logger.info("=" * 70)
    logger.info("PHISHLENS MODEL BENCHMARKING STARTED")
    logger.info("=" * 70)

    # --------------------------------------
    # 1. PREPARE DATASET
    # --------------------------------------

    logger.info("Preparing dataset...")

    train_path, val_path, test_path = prepare_dataset(
        data_path,
        "datasets"
    )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df["text"].tolist()
    y_train = train_df["label_num"].astype(int).tolist()

    X_val = val_df["text"].tolist()
    y_val = val_df["label_num"].astype(int).tolist()

    X_test = test_df["text"].tolist()
    y_test = test_df["label_num"].astype(int).tolist()

    logger.info(
        f"Training samples: {len(X_train)}"
    )

    logger.info(
        f"Validation samples: {len(X_val)}"
    )

    logger.info(
        f"Test samples: {len(X_test)}"
    )

    # --------------------------------------
    # 2. BENCHMARK CLASSICAL MODELS
    # --------------------------------------

    classical_results, summary_df = benchmark_classical_models(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    )

    # --------------------------------------
    # 3. OPTIONAL DISTILBERT
    # --------------------------------------

    if run_distilbert:

        logger.info(
            "DistilBERT benchmarking enabled."
        )

        bert_result = benchmark_distilbert(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            epochs=epochs
        )

        summary_df = pd.concat(
            [
                summary_df,
                pd.DataFrame([bert_result])
            ],
            ignore_index=True
        )

    else:

        logger.info(
            "DistilBERT skipped. "
            "Set run_distilbert=True to enable it."
        )

    # --------------------------------------
    # 4. SAVE BENCHMARK REPORT
    # --------------------------------------

    os.makedirs("experiments", exist_ok=True)

    report_path = "experiments/benchmark_report.csv"

    summary_df.to_csv(
        report_path,
        index=False
    )

    logger.info(
        f"Benchmark report saved to {report_path}"
    )

    # --------------------------------------
    # 5. PRINT MODEL COMPARISON
    # --------------------------------------

    logger.info("=" * 100)

    logger.info(
        "MODEL COMPARISON SUMMARY"
    )

    logger.info("=" * 100)

    logger.info(
        "\n" + summary_df.to_string(index=False)
    )

    # --------------------------------------
    # 6. GENERATE CHARTS
    # --------------------------------------

    generate_charts(summary_df)

    # --------------------------------------
    # 7. FINAL SUMMARY
    # --------------------------------------

    best_model_name = max(
        classical_results,
        key=lambda name: (
            classical_results[name]["validation_metrics"]["f1"],
            classical_results[name]["validation_metrics"]["roc_auc"]
        )
    )

    logger.info("=" * 70)

    logger.info(
        f"Best classical model: {best_model_name}"
    )

    logger.info(
        "Saved model: best_model.pkl"
    )

    logger.info(
        f"Benchmark report: {report_path}"
    )

    logger.info(
        "Benchmark charts: experiments/"
    )

    logger.info(
        "PHISHLENS BENCHMARKING COMPLETED"
    )

    logger.info("=" * 70)

    return summary_df


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

# if __name__ == "__main__":

    # DistilBERT is disabled by default to avoid
    # unexpectedly long CPU training.

    # run_benchmarks(
    #     data_path="spam.csv",
    #     run_distilbert=False,
    #     epochs=1
    # )

if __name__ == "__main__":
    run_benchmarks(
        epochs=1,
        run_distilbert=True
    )
