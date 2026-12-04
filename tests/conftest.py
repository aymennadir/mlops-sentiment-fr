"""Configuration commune des tests."""

import matplotlib

# Backend sans fenêtre : les tests dessinent des graphiques sans ouvrir d'interface (CI, Docker)
matplotlib.use("Agg")
