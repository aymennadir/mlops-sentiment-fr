"""Pipeline - étape download : télécharger Allociné et le sauvegarder en Parquet."""

from pathlib import Path

from datasets import load_dataset

from src.config import load_params


def download(dataset_name: str, folder: str) -> None:
    """Télécharge le dataset et écrit un fichier .parquet par split."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(dataset_name)  # contient 3 splits : train, validation, test
    for split_name, split in dataset.items():
        split.to_pandas().to_parquet(f"{folder}/{split_name}.parquet")
        print(f"{split_name} : {len(split)} avis")


if __name__ == "__main__":
    params = load_params()
    download(params["data"]["hf_dataset"], params["data"]["raw_dir"])
