"""Tests de comportement (cas difficiles) : fichiers, évaluation, données d'entraînement."""

import pandas as pd
import pytest

from src.config import load_params
from src.models import behavior

LABELS = {0: "negatif", 1: "positif"}
PARAMS = load_params()["cas_difficiles"]


def normalize(text: str) -> str:
    """Pour comparer deux phrases sans tenir compte de la casse ni de la ponctuation finale."""
    return " ".join(text.lower().strip(" .!?…").split())


@pytest.mark.parametrize("key", ["test_file", "train_file"])
def test_case_files_are_valid(key):
    cases = behavior.load_cases(PARAMS[key])
    assert len(cases) > 0
    assert set(cases["etiquette"]) <= set(LABELS.values())
    assert cases["texte"].str.len().min() > 0
    assert not cases["texte"].duplicated().any()  # pas de phrase en double


def test_no_test_sentence_is_used_for_training():
    # Sinon le test mesurerait la mémoire du modèle, pas sa compréhension
    test = set(behavior.load_cases(PARAMS["test_file"])["texte"].map(normalize))
    train = set(behavior.load_cases(PARAMS["train_file"])["texte"].map(normalize))
    assert test.isdisjoint(train), sorted(test & train)


def test_both_files_cover_the_same_categories_with_both_labels_for_negations():
    test = behavior.load_cases(PARAMS["test_file"])
    train = behavior.load_cases(PARAMS["train_file"])
    assert set(test["categorie"]) == set(train["categorie"])
    # Négations dans les deux sens : « pas » ne doit pas devenir un mot « positif »
    for cases in (test, train):
        assert set(cases.loc[cases["categorie"] == "negation", "etiquette"]) == {
            "positif",
            "negatif",
        }


def test_load_cases_reads_category_label_and_text(tmp_path):
    path = tmp_path / "cas.yaml"
    path.write_text(
        "negation:\n  positif:\n    - Pas mauvais.\n  negatif:\n    - Pas terrible.\n"
        "ironie:\n  negatif:\n    - '  Bravo, quelle sieste.  '\n",
        encoding="utf-8",
    )
    assert behavior.load_cases(path).to_dict("records") == [
        {"texte": "Pas mauvais.", "etiquette": "positif", "categorie": "negation"},
        {"texte": "Pas terrible.", "etiquette": "negatif", "categorie": "negation"},
        {"texte": "Bravo, quelle sieste.", "etiquette": "negatif", "categorie": "ironie"},
    ]


def test_evaluate_counts_successes_per_category_and_lists_failures():
    cases = pd.DataFrame(
        {
            "texte": ["pas mauvais", "pas terrible", "bravo la sieste", "quelle daube"],
            "etiquette": ["positif", "negatif", "negatif", "negatif"],
            "categorie": ["negation", "negation", "ironie", "familier"],
        }
    )

    def predict(texts):  # se trompe sur « pas mauvais » et sur l'ironie
        return [0, 0, 1, 0]

    result = behavior.evaluate(predict, cases, LABELS)
    assert (result["reussis"], result["total"]) == (2, 4)
    assert result["taux_reussite"] == 0.5
    assert result["par_categorie"] == {"familier": 1.0, "ironie": 0.0, "negation": 0.5}
    assert [(f["texte"], f["predit"]) for f in result["echecs"]] == [
        ("pas mauvais", "negatif"),
        ("bravo la sieste", "positif"),
    ]


def test_training_data_converts_labels_and_repeats_examples():
    cases = pd.DataFrame(
        {"texte": ["pas mauvais", "pas terrible"], "etiquette": ["positif", "negatif"]}
    )
    data = behavior.as_training_data(cases, LABELS, repeat=3)
    assert len(data) == 6
    assert data.groupby("review")["label"].unique().map(list).to_dict() == {
        "pas mauvais": [1],
        "pas terrible": [0],
    }


def test_training_data_rejects_unknown_labels():
    cases = pd.DataFrame({"texte": ["bof"], "etiquette": ["neutre"]})
    with pytest.raises(ValueError, match="neutre"):
        behavior.as_training_data(cases, LABELS, repeat=1)
