"""Pipeline - étape prepare : nettoyer, éviter les fuites, échantillonner, sauvegarder."""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params


def clean(df: pd.DataFrame, min_chars: int, max_chars: int) -> pd.DataFrame:
    """Normalise les espaces, coupe les avis trop longs, retire les trop courts et les doublons."""
    df = df.dropna().copy()
    df["review"] = df["review"].apply(lambda text: " ".join(text.split())[:max_chars])
    df = df[df["review"].str.len() >= min_chars]
    return df.drop_duplicates(subset="review")


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Tire n avis en gardant la même proportion de positifs et de négatifs."""
    sampled, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sampled


def prepare(params: dict) -> dict:
    """Lit data/raw, prépare train/val/test, les écrit dans data/processed, renvoie des stats."""
    cfg, seed = params["data"], params["seed"]
    raw, mn, mx = cfg["raw_dir"], cfg["min_chars"], cfg["max_chars"]

    # 1. Lire et nettoyer les 3 fichiers bruts
    train = clean(pd.read_parquet(f"{raw}/train.parquet"), mn, mx)
    val = clean(pd.read_parquet(f"{raw}/validation.parquet"), mn, mx)
    test = clean(pd.read_parquet(f"{raw}/test.parquet"), mn, mx)

    # 2. Anti-fuite : un avis du test (ou de val) ne doit jamais être dans le train
    val = val[~val["review"].isin(test["review"])]
    train = train[~train["review"].isin(test["review"]) & ~train["review"].isin(val["review"])]

    # 3. Échantillonner puis sauvegarder
    splits = {
        "train": sample(train, cfg["n_train"], seed),
        "val": sample(val, cfg["n_val"], seed),
        "test": sample(test, cfg["n_test"], seed),
    }
    Path(cfg["processed_dir"]).mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, df in splits.items():
        df.to_parquet(f"{cfg['processed_dir']}/{name}.parquet", index=False)
        stats[name] = {"n": len(df), "positive_ratio": round(float(df["label"].mean()), 4)}
        print(f"{name} : {len(df)} avis, {stats[name]['positive_ratio']:.0%} positifs")
    return stats


if __name__ == "__main__":
    params = load_params()
    stats = prepare(params)
    stats_path = Path(params["data"]["stats_path"])
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))
