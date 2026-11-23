"""Tests du pipeline de données, sur de petites fausses données (sans Internet)."""

import pandas as pd
from datasets import Dataset, DatasetDict

from src.data import download as download_module
from src.data.prepare import clean, prepare, sample


def fake_reviews(prefix: str, n: int) -> pd.DataFrame:
    """Crée n faux avis uniques : moitié positifs, moitié négatifs."""
    return pd.DataFrame(
        {
            "review": [f"{prefix} : avis numéro {i}" for i in range(n)],
            "label": [i % 2 for i in range(n)],
        }
    )


def test_clean():
    df = pd.DataFrame(
        {"review": ["  Très   bon film  ", "Très bon film", "court", None], "label": [1, 1, 0, 1]}
    )
    result = clean(df, min_chars=10, max_chars=100)
    # espaces corrigés ; doublon, avis trop court et avis vide retirés
    assert result["review"].tolist() == ["Très bon film"]


def test_sample_keeps_balance():
    result = sample(fake_reviews("x", 100), n=20, seed=42)
    assert len(result) == 20
    assert result["label"].mean() == 0.5


def test_prepare_removes_leakage(tmp_path):
    # Faux fichiers bruts, avec une fuite volontaire : 5 avis du test copiés dans le train
    raw = tmp_path / "raw"
    raw.mkdir()
    test = fake_reviews("test", 40)
    pd.concat([fake_reviews("train", 100), test.head(5)]).to_parquet(raw / "train.parquet")
    fake_reviews("val", 40).to_parquet(raw / "validation.parquet")
    test.to_parquet(raw / "test.parquet")
    params = {
        "seed": 42,
        "data": {
            "raw_dir": str(raw),
            "processed_dir": str(tmp_path / "processed"),
            "min_chars": 5,
            "max_chars": 500,
            "n_train": 60,
            "n_val": 20,
            "n_test": 20,
        },
    }

    stats = prepare(params)

    assert stats["train"]["n"] == 60
    train = pd.read_parquet(tmp_path / "processed" / "train.parquet")
    assert not set(train["review"]) & set(test["review"])  # aucun avis du test dans le train


def test_download(tmp_path, monkeypatch):
    fake = DatasetDict({"train": Dataset.from_dict({"review": ["a", "b"], "label": [0, 1]})})
    # on remplace le vrai téléchargement par un faux dataset : pas besoin d'Internet
    monkeypatch.setattr(download_module, "load_dataset", lambda name: fake)
    download_module.download("faux/dataset", str(tmp_path))
    assert len(pd.read_parquet(tmp_path / "train.parquet")) == 2
