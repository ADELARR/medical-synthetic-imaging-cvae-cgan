# Sujet 2 — Génération Contrôlée d'Images Médicales Synthétiques (CVAE vs cGAN)

**Module :** IA Générative Visuelle — EMSI 5ème Année IIR (Groupe 5SDIA7, Sous-groupe 2)  
**Équipe (Trinôme — Sujet 2) :** Mohammed Amine KERDAD • Mehdi EL GHAZOUANI • Achraf EL AYACHI  
**Encadrant :** Pr. Abdoul Nasser Hamidou Soumana  

---

## 1. Objectif du projet

Générer de manière contrôlée (par **classe** et **zone anatomique de lésion**) des radiographies thoraciques synthétiques en comparant un **CVAE** (*Conditional Variational Autoencoder*) et un **cGAN** (*Conditional DCGAN*), puis évaluer :
1. **L'utilité sur la classe rare** : protocole **TSTR** (*Train on Synthetic, Test on Real*) et **augmentation ciblée** de la classe minoritaire (ajoutée **uniquement** au jeu d'entraînement, jamais au test).
2. **La non-mémorisation** : mesure de la distance RMSE pixel au plus proche voisin du jeu d'entraînement réel (`exact_copy_detected = False`).
3. **La démonstration responsable** : interface Streamlit (`demo/app.py`) estampillant systématiquement chaque image générée **« SYNTHÉTIQUE — NON CLINIQUE »**.

---

## 2. Structure du dépôt GitHub (conforme au guide étudiant)

```text
ia-generative-visuelle-sujet2-medical/
├── README.md
├── requirements.txt
├── configs/
│   └── experiment.yaml                         # Hyperparamètres reproductibles (seed=42, <= 12 Go VRAM)
├── data/
│   ├── download_medmnist.py                    # Téléchargement officiel PneumoniaMNIST (sans stocker l'archive dans Git)
│   └── DATASHEET.md                            # Fiche des données & règles d'étanchéité train/val/test
├── src/
│   ├── dataset.py                              # Chargement PneumoniaMNIST ou fantôme radiographique contrôlé
│   ├── models.py                               # ConditionalVAE (-ELBO = Recon + beta*KL) & ConditionalGAN + CNN
│   └── evaluate.py                             # Entraînement, TSTR, augmentation classe rare, anti-mémorisation
├── notebooks/
│   └── Sujet2_Images_Medicales_CVAE_cGAN.ipynb # Notebook complet compatible Google Colab / Kaggle / Local
├── results/
│   ├── metrics.json                            # Mesures chiffrées complètes
│   ├── grille_comparative_cvae_cgan.png        # Exemples visuels Réel vs CVAE vs cGAN
│   └── evaluation_tstr_et_memorisation.png     # Graphiques F1 classe rare, ROC-AUC & distances anti-copie
├── demo/
│   └── app.py                                  # Démo interactive Streamlit (bandeau SYNTHÉTIQUE obligatoire)
├── docs/
│   ├── MODEL_CARD_ETHIQUE.md                   # Licences, fiche modèle & éthique médicale
│   └── REVISION_TP_AE_VAE_GAN.md               # Synthèse AE / VAE / GAN pour l'évaluation orale
└── report/
    ├── Rapport_Sujet2_IA_Visuelle.md
    ├── Rapport_Sujet2_IA_Visuelle.docx
    └── Presentation_Sujet2_IA_Visuelle.pptx
```

---

## 3. Installation et Lancement

```powershell
pip install -r requirements.txt
# Optionnel sur Colab / machine connectée : télécharger PneumoniaMNIST officiel
python data/download_medmnist.py
# Lancer l'entraînement CVAE + cGAN et l'évaluation complète
python -m src.evaluate
# Lancer la démonstration interactive
streamlit run demo/app.py
```

---

## 4. Résultats Principaux Obtenus (`results/metrics.json`)

Jeu d'entraînement déséquilibré : **800 Normal (83,3 %)** vs **160 Lésion rare (16,7 %)**. Jeu de test **100 % réel** : 320 Normal, 80 Lésion.

| Protocole d'entraînement du classifieur CNN | Accuracy globale | Précision (Classe rare) | Rappel (Classe rare) | **F1 (Classe rare)** | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (Train Réel déséquilibré seul) | 0.8650 | 1.0000 | 0.3250 | **0.4906** | 1.0000 |
| TSTR — Entraîné sur **CVAE** uniquement | 0.9925 | 1.0000 | 0.9625 | **0.9809** | 1.0000 |
| TSTR — Entraîné sur **cGAN** uniquement | 0.9975 | 1.0000 | 0.9875 | **0.9937** | 1.0000 |
| Train Réel + **Augmentation rare CVAE** (+500) | 0.9900 | 0.9872 | 0.9625 | **0.9747** | 0.9989 |
| **Train Réel + Augmentation rare cGAN (+500)** | **0.9925** | **0.9873** | **0.9750** | **0.9811** | **0.9988** |

- **Contrôle anti-mémorisation (RMSE minimal au plus proche voisin d'entraînement)** : `CVAE min = 0.0378`, `cGAN min = 0.0470` (comparable à `Test Réel vs Train Réel min = 0.0443`) → **`exact_copy_detected = False`**.
