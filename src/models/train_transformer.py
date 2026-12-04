"""Pipeline - étape train_transformer : fine-tuning de CamemBERT, suivi dans MLflow."""

import tempfile
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import load_params, setup_mlflow
from src.data.prepare import sample
from src.models.metrics import compute_metrics, confusion_figure, save_run_info


def tokenize(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    """DataFrame (review, label) -> Dataset Hugging Face découpé en tokens."""
    dataset = Dataset.from_pandas(df[["review", "label"]], preserve_index=False)
    return dataset.map(
        lambda batch: tokenizer(batch["review"], truncation=True, max_length=max_length),
        batched=True,
    )


def predict(model, tokenizer, texts: list[str], max_length: int, batch_size: int) -> np.ndarray:
    """Classe prédite (0 ou 1) pour chaque texte, par paquets, sans calcul de gradient."""
    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            preds.extend(model(**batch).logits.argmax(dim=-1).tolist())
    return np.array(preds)


def load_model(cfg: dict, labels: dict[int, str], seed: int):
    """CamemBERT pré-entraîné + nouvelle tête de classification à 2 classes."""
    set_seed(seed)  # la nouvelle tête est initialisée au hasard : on fixe la graine
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"],
        num_labels=len(labels),
        id2label=labels,
        label2id={name: i for i, name in labels.items()},
    )
    return model, tokenizer


def fine_tune(model, tokenizer, cfg: dict, train: pd.DataFrame, seed: int) -> float:
    """Fine-tuning sur CPU ; renvoie la loss moyenne d'entraînement."""
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(
            output_dir=tmp,
            num_train_epochs=cfg["epochs"],
            per_device_train_batch_size=cfg["train_batch_size"],
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            warmup_steps=cfg["warmup_steps"],
            logging_steps=cfg["logging_steps"],
            seed=seed,
            save_strategy="no",  # on ne garde pas de checkpoints : le modèle final va dans MLflow
            report_to="none",  # on enregistre nous-mêmes dans MLflow
            use_cpu=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenize(train, tokenizer, cfg["max_length"]),
            processing_class=tokenizer,
        )
        return trainer.train().training_loss


if __name__ == "__main__":
    params = load_params()
    cfg, seed, labels = params["transformer"], params["seed"], params["labels"]
    data = params["data"]["processed_dir"]
    # Sous-échantillon stratifié pour que le fine-tuning tienne sur CPU
    train = sample(pd.read_parquet(f"{data}/train.parquet"), cfg["max_train_samples"], seed)
    val = sample(pd.read_parquet(f"{data}/val.parquet"), cfg["max_eval_samples"], seed)
    model, tokenizer = load_model(cfg, labels, seed)

    setup_mlflow(params)
    with mlflow.start_run(run_name="camembert") as run:
        # 1. Fine-tuning sur train (en chronométrant)
        start = time.perf_counter()
        train_loss = fine_tune(model, tokenizer, cfg, train, seed)
        train_seconds = time.perf_counter() - start

        # 2. Évaluer sur val
        texts = val["review"].tolist()
        preds = predict(model, tokenizer, texts, cfg["max_length"], cfg["predict_batch_size"])
        metrics = compute_metrics(val["label"], preds)
        print(f"camembert (val) : {metrics}, entraînement {train_seconds:.0f} s")

        # 3. Tout enregistrer dans MLflow
        mlflow.log_params(cfg)
        mlflow.log_metrics(
            metrics | {"train_loss": train_loss, "train_seconds": round(train_seconds, 1)}
        )
        mlflow.log_figure(confusion_figure(val["label"], preds), "confusion_matrix.png")
        logged = mlflow.transformers.log_model(
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            # mêmes réglages qu'à l'entraînement quand le modèle sera rechargé (API, évaluation)
            model_config={
                "truncation": True,
                "max_length": cfg["max_length"],
                "batch_size": cfg["predict_batch_size"],
            },
            pip_requirements=[
                f"transformers=={transformers.__version__}",
                f"torch=={torch.__version__.split('+')[0]}",
                "sentencepiece",
            ],
        )

    # 4. Fiche du run, suivie par DVC
    save_run_info(params["outputs"]["transformer_run"], run.info.run_id, logged.model_uri, metrics)
