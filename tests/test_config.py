"""Tests du chargement de configuration."""

from pathlib import Path

import pytest

from src.config import load_params

REQUIRED_SECTIONS = {
    "seed",
    "data",
    "labels",
    "baseline",
    "transformer",
    "optuna",
    "mlflow",
    "registry",
    "monitoring",
}


def test_params_yaml_contains_all_sections() -> None:
    params = load_params()
    assert params.keys() >= REQUIRED_SECTIONS


def test_data_split_sizes_are_positive() -> None:
    data = load_params()["data"]
    assert all(data[k] > 0 for k in ("n_train", "n_val", "n_test"))


def test_params_path_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text("seed: 7\n", encoding="utf-8")
    monkeypatch.setenv("PARAMS_PATH", str(custom))
    assert load_params() == {"seed": 7}


def test_missing_params_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "absent.yaml")


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_params(bad)
