# Rapport de Projet — IA Générative Visuelle (Sujet 2)

**Titre :** Génération contrôlée d'images médicales synthétiques : comparaison CVAE vs cGAN, utilité sur classe rare et vérification anti-mémorisation  
**Sous-groupe 2 — Sujet 2 :** Mohammed Amine KERDAD • Mehdi EL GHAZOUANI • Achraf EL AYACHI  
**Encadrant :** Pr. Abdoul Nasser Hamidou Soumana — EMSI 5ème Année IIR (5SDIA7), 2026/2027  

---

## 1. Introduction et Motivation Médicale

En imagerie médicale (radiographie thoracique, dermoscopie), les jeux de données cliniques souffrent d'un **fort déséquilibre de classes** : les cas pathologiques rares ou localisés dans certains lobes sont sous-représentés par rapport aux examens normaux. Un classifieur supervisé entraîné directement sur une telle distribution affiche souvent une bonne précision globale mais un **rappel très faible sur la classe rare**, manquant la majorité des lésions.

Ce projet évalue dans quelle mesure deux familles de modèles génératifs conditionnels — un **Autoencodeur Variationnel Conditionnel (CVAE)** et un **Réseau Antagoniste Génératif Conditionnel (cGAN)** — permettent de générer à la demande des images contrôlées par **étiquette clinique** et **zone anatomique**, afin d'améliorer la détection de la classe minoritaire sans recopier les images d'entraînement.

---

## 2. Données et Protocole Expérimental Strict

- **Modalité unique** : radiographie thoracique en niveaux de gris ($32 \times 32 \times 1$), compatible avec **PneumoniaMNIST** (*MedMNIST+*, script `data/download_medmnist.py`) et un fantôme radiographique contrôlé à 4 quadrants pulmonaires (`src/dataset.py`).
- **Déséquilibre réaliste** : l'ensemble d'entraînement comporte **800 examens normaux (83,3 %)** contre seulement **160 examens avec lésion/opacité (16,7 %)**.
- **Étanchéité stricte des données** : l'ensemble de validation (240 images) et l'ensemble de test (400 images : 320 normaux, 80 lésions) contiennent **exclusivement des images réelles**. Les images synthétiques ne sont ajoutées qu'au jeu d'entraînement.

---

## 3. Architectures Comparées : CVAE vs cGAN

Le vecteur de conditionnement $c \in \{0,1\}^6$ concatène l'encodage one-hot de la classe (`Normal` vs `Lésion`) et du quadrant pulmonaire (`Gauche-Sup`, `Gauche-Inf`, `Droit-Sup`, `Droit-Inf`).

### 3.1 Conditional VAE (`ConditionalVAE`, `latent_dim = 24`, $\beta = 0.4$)
- **Encodeur** $q_\phi(z|x, c)$ : projette la condition en carte spatiale concaténée à l'image, suivie de deux blocs convolutifs (`Conv2D` 32 puis 64 filtres, pas 2) produisant $(\mu, \log \sigma^2)$ et l'échantillon reparamétré $z = \mu + \sigma \odot \varepsilon$.
- **Décodeur** $p_\theta(x|z, c)$ : deux blocs `Conv2DTranspose` (64 puis 32 filtres) reconstruisant l'image normalisée dans $[0,1]$.
- **Fonction objectif** : $-\text{ELBO} = \|x - \hat{x}\|_2^2 + \beta \cdot D_{\text{KL}}(q_\phi(z|x,c) \,\|\, \mathcal{N}(0,I))$. Entraînement stable et rapide (**17,24 s** pour 22 époques), produisant des contours anatomiques réguliers mais légèrement lissés.

### 3.2 Conditional DCGAN (`ConditionalGAN`, `latent_dim = 24`)
- **Générateur** $G(z, c)$ : projection dense suivie de `BatchNormalization`, `LeakyReLU(0.2)` et deux `Conv2DTranspose` (64 puis 32 filtres).
- **Discriminateur** $D(x, c)$ : convolutions à pas 2 avec `LeakyReLU(0.2)`, `Dropout(0.25)` et *label smoothing* ($0.9$) pour stabiliser le jeu minimax.
- **Comportement** : temps d'entraînement de **31,22 s** (28 époques) ; textures hautes fréquences plus nettes que le CVAE.

---

## 4. Évaluation Quantitative : TSTR, Classe Rare et Anti-Mémorisation

### 4.1 Utilité pour un classifieur CNN aval (Test 100 % réel)

| Scénario d'entraînement | Accuracy | Précision (Rare) | Rappel (Rare) | F1 (Rare) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 1. Baseline (Train réel déséquilibré) | 0.8650 | 1.0000 | 0.3250 | 0.4906 | 1.0000 |
| 2. TSTR — Synthétique CVAE seul (500/500) | 0.9925 | 1.0000 | 0.9625 | 0.9809 | 1.0000 |
| 3. TSTR — Synthétique cGAN seul (500/500) | 0.9975 | 1.0000 | 0.9875 | 0.9937 | 1.0000 |
| 4. Train réel + 500 rares CVAE | 0.9900 | 0.9872 | 0.9625 | 0.9747 | 0.9989 |
| 5. Train réel + 500 rares cGAN | 0.9925 | 0.9873 | 0.9750 | 0.9811 | 0.9988 |

**Analyse :** sur le jeu déséquilibré initial, le CNN souffre d'un rappel critique de **32,5 %** sur la classe pathologique (`F1 = 0,4906`). L'injection de 500 images synthétiques de la classe rare fait bondir le rappel à **96,25 % (CVAE)** et **97,50 % (cGAN)**, portant le F1 de la classe rare à **0,9811**. Le protocole **TSTR** confirme que les distributions apprises capturent fidèlement les biomarqueurs visuels discriminants.

### 4.2 Vérification de non-recopie des images d'entraînement
Pour écarter tout risque de mémorisation d'un patient réel, nous mesurons pour 200 images synthétiques la distance RMSE minimale par pixel à l'intégralité des 960 images d'entraînement :
- **Test réel vs Train réel** : moyenne `0.0476` (minimum `0.0443`)
- **Synthétique CVAE vs Train réel** : moyenne `0.0393` (minimum `0.0378`)
- **Synthétique cGAN vs Train réel** : moyenne `0.0530` (minimum `0.0470`)
- **Copie exacte détectée (`RMSE < 0.001`)** : **Aucune (`False`)**. Les deux générateurs interpolent de nouvelles variations anatomiques sans dupliquer les exemples d'apprentissage.

---

## 5. Démonstration Interactive et Considérations Éthiques

L'application `demo/app.py` (Streamlit) permet à l'utilisateur de sélectionner le modèle (`CVAE` ou `cGAN`), la classe clinique et le lobe pulmonaire ciblé, puis affiche 4 propositions contrôlées portant obligatoirement le bandeau **« SYNTHÉTIQUE — NON CLINIQUE »**. Conformément à notre fiche éthique (`docs/MODEL_CARD_ETHIQUE.md`), ces images sont strictement réservées à la recherche pédagogique et à l'augmentation de données supervisée.
