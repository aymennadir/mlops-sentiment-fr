"""Indicateurs simples calculés sur chaque texte, comparés par Evidently.

Un modèle de texte ne voit pas des colonnes de chiffres : on résume donc chaque avis par
quelques mesures faciles à expliquer. Si elles changent beaucoup entre l'entraînement et
la production (avis plus courts, plus de #, @ ou d'emojis...), les données ont dérivé.
"""

import pandas as pd

FEATURES = {
    "nb_caracteres": "Longueur de l'avis, en caractères",
    "nb_mots": "Nombre de mots",
    "longueur_mot_moyenne": "Longueur moyenne d'un mot",
    "part_non_lettres": "Part de caractères ni lettres ni espaces (#, @, emojis, chiffres...)",
    "part_majuscules": "Part de lettres en majuscules",
}


def text_features(texts: pd.Series) -> pd.DataFrame:
    """Une ligne par texte, une colonne par indicateur de FEATURES."""
    texts = texts.fillna("").astype(str)
    n_chars = texts.str.len()
    words = texts.str.split()
    n_words = words.str.len()
    letters = texts.map(lambda t: sum(c.isalpha() for c in t))  # accents compris
    spaces = texts.map(lambda t: sum(c.isspace() for c in t))
    uppers = texts.map(lambda t: sum(c.isupper() for c in t))
    safe = n_chars.where(n_chars > 0, 1)  # évite la division par zéro sur un texte vide
    return pd.DataFrame(
        {
            "nb_caracteres": n_chars,
            "nb_mots": n_words,
            "longueur_mot_moyenne": (n_chars - spaces) / n_words.where(n_words > 0, 1),
            "part_non_lettres": (n_chars - letters - spaces) / safe,
            "part_majuscules": uppers / letters.where(letters > 0, 1),
        },
        index=texts.index,
    ).astype(float)
