# Fiche du Modèle, Licences & Réflexion Éthique (Model Card)

## 1. Identification des modèles
- **Modèles comparés** : `ConditionalVAE` ($\beta = 0.4$, dimension latente $24$) et `ConditionalGAN` (DCGAN conditionnel, dimension latente $24$).
- **Conditionnement explicite** : vecteur $c \in \{0,1\}^6$ encodant la classe clinique (`0 = Normal`, `1 = Opacité/Lésion`) et la localisation anatomique (4 quadrants pulmonaires).
- **Empreinte matérielle** : $< 500\text{ Mo}$ de mémoire vive / VRAM (largement sous la limite de $12\text{ Go}$ de Google Colab / Kaggle).

## 2. Licences
- Code source du projet : **MIT License** (usage académique EMSI 2026/2027).
- Données *PneumoniaMNIST / MedMNIST* : **CC BY 4.0**.

## 3. Réflexion Éthique et Risques Médicaux
1. **Interdiction d'usage diagnostique clinique** : les images générées servent uniquement à l'étude méthodologique du rééquilibrage de classes rares. Toute image affichée dans la démo (`demo/app.py`) porte obligatoirement un bandeau rouge **« SYNTHÉTIQUE — NON CLINIQUE »**.
2. **Protection de la vie privée (Anti-mémorisation)** : un modèle génératif surentraîné sur une petite cohorte médicale pourrait mémoriser et divulguer la radiographie d'un vrai patient. Notre pipeline `src/evaluate.py` vérifie systématiquement la distance RMSE au plus proche voisin du jeu d'entraînement réel (`exact_copy_detected = False`).
3. **Biais d'amplification** : augmenter excessivement une classe rare avec un générateur souffrant de *mode collapse* risque d'induire des faux positifs stéréotypés ; d'où l'évaluation obligatoire sur un jeu de test **100 % réel**.
