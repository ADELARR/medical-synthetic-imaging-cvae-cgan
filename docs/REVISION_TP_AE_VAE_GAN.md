# Aide-Mémoire Soutenance & Révision TP (AE • VAE • GAN)
*À maîtriser pour la soutenance du 31 décembre 2026 (Pr. Abdoul Nasser Hamidou Soumana)*

---

## 1. Autoencodeur classique (AE) vs Autoencodeur Variationnel (VAE / CVAE)

### Limites de l'Autoencodeur déterministe (AE) — *vues au tableau en cours*
1. **On ne connaît pas la zone valide de l'espace latent** : l'encodeur projette chaque image $x$ vers un point isolé $z \in \mathbb{R}^d$ sans contrainte de distribution globale.
2. **Présence de « trous » dans l'espace latent** : si l'on tire un vecteur $z$ au hasard entre deux clusters, le décodeur produit une image incohérente ou bruitée. Un AE sait **reconstruire**, mais génère mal de nouveaux exemples.

### Apport du VAE et formulation de la perte (`-ELBO`)
- L'encodeur prédit une **distribution gaussienne** $(\mu(x), \log \sigma^2(x))$ plutôt qu'un point unique, et l'on échantillonne via l'**astuce de reparamétrisation** :
  $$z = \mu + \sigma \odot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$
- On minimise l'opposé de la borne inférieure variationnelle (**$-ELBO$**) :
  $$-\text{ELBO} = \underbrace{\mathcal{L}_{\text{reconstruction}}(x, \hat{x})}_{\text{BCE ou MSE : fidélité}} + \beta \cdot \underbrace{D_{\text{KL}}\!\left(q_\phi(z|x) \,\|\, \mathcal{N}(0, I)\right)}_{\text{Régularisation de l'espace latent}}$$
- **Limites du VAE** (*notées au tableau*) :
  1. **Images légèrement floues** : la perte pixel-à-pixel (BCE/MSE) moyenne les hautes fréquences incertaines.
  2. **Compromis sur le choix de $\beta$** ($\beta$-VAE) : $\beta$ trop grand écrase l'information vers $\mathcal{N}(0, I)$ (*posterior collapse*, images très floues) ; $\beta$ trop petit recrée des trous comme un AE.
- **CVAE (Conditional VAE — utilisé dans notre Sujet 2)** : on concatène la condition $c$ (classe + zone anatomique) à l'entrée de l'encodeur $q_\phi(z|x,c)$ et du décodeur $p_\theta(x|z,c)$ pour contrôler la génération.

---

## 2. Les 3 Architectures du GAN & Pipeline Génération → Démonstration

1. **GAN Vanilla (MLP — Goodfellow 2014)** : couches entièrement connectées (`Dense`), jeu minimax entre Générateur $G(z)$ et Discriminateur $D(x)$ ; limité aux très petites images (MNIST $28\times28$), sensible au *mode collapse*.
2. **DCGAN (Deep Convolutional GAN)** : remplace les couches `Dense` et le `MaxPooling` par des convolutions à pas (`Conv2D` avec `stride=2` dans $D$) et convolutions transposées (`Conv2DTranspose` dans $G$), avec `BatchNormalization` et `LeakyReLU`. Produit des textures nettes sans le flou du VAE.
3. **cGAN (Conditional GAN — utilisé dans notre Sujet 2)** : injecte l'étiquette ou le masque $c$ à la fois dans $G(z, c)$ et dans $D(x, c)$, permettant de générer à la demande une image de la **classe rare** dans une **zone précise**.

### Pipeline complet (de la génération à la démonstration)
1. **Préparation & Découpage strict** : séparation `train / val / test` ; les images synthétiques ne touchent **jamais** `val` ni `test`.
2. **Entraînement conditionnel** : apprentissage de `CVAE` et `cGAN` sur `train` uniquement.
3. **Contrôle qualité & sécurité** :
   - **Utilité (TSTR & Augmentation classe rare)** : mesure du gain de `F1` et `Recall` sur la classe minoritaire réelle.
   - **Anti-mémorisation** : calcul de la distance au plus proche voisin d'entraînement pour prouver que le modèle n'a recopié aucun patient réel.
4. **Démonstration responsable** : application interactive (`demo/app.py`) ajoutant systématiquement un bandeau **« SYNTHÉTIQUE — NON CLINIQUE »**.
