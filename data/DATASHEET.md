# Fiche des Données (Datasheet) — Sujet 2 : Images Médicales Contrôlées

- **Modalité choisie** : Radiographie thoracique en niveaux de gris ($32\times32\times1$ ou $64\times64\times1$).
- **Jeu de référence** : **PneumoniaMNIST** (collection *MedMNIST v2*, licence CC BY 4.0, dérivé de radiographies thoraciques pédiatriques anonymisées — Kermany et al.).
- **Script de téléchargement** : `python data/download_medmnist.py` (aucune archive lourde stockée dans Git, conformément aux consignes).
- **Mode hors-ligne reproductible** : En l'absence de connexion réseau, `src/dataset.py` génère un fantôme radiographique contrôlé reproduisant la silhouette thoracique et une classe rare déséquilibrée (`Classe 1 = Opacité/Lésion` à **16,7 %**, localisée dans 4 zones pulmonaires : lobe gauche sup./inf., lobe droit sup./inf.).
- **Règle stricte d'étanchéité** :
  - Découpage fixe `train / val / test` (`seed = 42`).
  - Les images synthétiques (CVAE et cGAN) ne sont **jamais** introduites dans `val` ni dans `test`.
