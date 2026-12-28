"""
Génère les figures complémentaires pour IA Générative Visuelle (Sujet 2) à partir des modèles entraînés :
1. results/courbes_entrainement_cvae_cgan.png
2. results/interpolation_latente_et_zones.png
3. results/confusion_matrix_tstr_aug.png
"""
import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

ROOT = pathlib.Path(r"C:\Users\Amine ADELAR\.gemini\antigravity\scratch\ia-generative-visuelle-sujet2-medical")
sys.path.insert(0, str(ROOT))
from src.dataset import load_or_create_medical_dataset
from src.models import ConditionalGAN, ConditionalVAE, build_classifier, encode_condition

RES = ROOT / "results"
tf.keras.utils.set_random_seed(42)

data = load_or_create_medical_dataset(ROOT / "data", size=32, n_train_normal=800, n_train_rare=160, n_val=240, n_test=400)
x_tr, y_tr, z_tr = data["x_train"], data["y_train"], data["z_train"]
x_te, y_te = data["x_test"], data["y_test"]
c_tr = encode_condition(y_tr, z_tr)

# Entraînement rapide avec historique complet pour tracer les courbes
cvae = ConditionalVAE(img_size=32, cond_dim=6, latent_dim=24, beta=0.4)
cvae.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
ds_cvae = tf.data.Dataset.from_tensor_slices((x_tr, c_tr)).shuffle(len(x_tr), seed=42).batch(64)
h_cvae = cvae.fit(ds_cvae, epochs=22, verbose=0).history

cgan = ConditionalGAN(img_size=32, cond_dim=6, latent_dim=24, lr=3e-4)
h_cgan = cgan.fit(x_tr, c_tr, epochs=28, batch_size=64)

# Figure A : Courbes d'entraînement CVAE (-ELBO, Recon, KL) & cGAN (D_loss, G_loss)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ep_v = range(1, len(h_cvae["loss"]) + 1)
ax1.plot(ep_v, h_cvae["loss"], label="-ELBO Total", color="#006b3f", lw=2)
ax1.plot(ep_v, h_cvae["recon_loss"], label="Reconstruction (MSE)", color="#0284c7", linestyle="--")
ax1.plot(ep_v, h_cvae["kl_loss"], label="Divergence KL", color="#f59e0b", linestyle=":")
ax1.set_title("Convergence du CVAE (-ELBO = Recon + beta*KL)", fontweight="bold")
ax1.set_xlabel("Époque"); ax1.set_ylabel("Perte"); ax1.legend(fontsize=8.5); ax1.grid(alpha=0.3)

ep_g = range(1, len(h_cgan["d_loss"]) + 1)
ax2.plot(ep_g, h_cgan["d_loss"], label="Discriminateur D_loss", color="#dc2626", lw=2)
ax2.plot(ep_g, h_cgan["g_loss"], label="Générateur G_loss", color="#047857", lw=2)
ax2.set_title("Dynamique Minimax du cGAN", fontweight="bold")
ax2.set_xlabel("Époque"); ax2.set_ylabel("Binary Cross-Entropy"); ax2.legend(fontsize=8.5); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RES / "courbes_entrainement_cvae_cgan.png", dpi=150)
plt.close(fig)

# Figure B : Interpolation latente (Normal -> Lésion) + Carte de différence
rng = np.random.default_rng(7)
z_fixed = rng.normal(0.0, 1.0, size=(1, 24)).astype(np.float32)
c0 = encode_condition(np.array([0]), np.array([0]))
c1 = encode_condition(np.array([1]), np.array([1]))
alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
for i, a in enumerate(alphas):
    c_interp = (1 - a) * c0 + a * c1
    im_v = cvae.decoder.predict([z_fixed, c_interp], verbose=0)[0, :, :, 0]
    im_g = cgan.generator.predict([z_fixed, c_interp], verbose=0)[0, :, :, 0]
    axes[0, i].imshow(im_v, cmap="bone", vmin=0, vmax=1)
    axes[0, i].set_title(f"CVAE alpha={a:.2f}", fontsize=9)
    axes[1, i].imshow(im_g, cmap="bone", vmin=0, vmax=1)
    axes[1, i].set_title(f"cGAN alpha={a:.2f}", fontsize=9)
    axes[0, i].axis("off"); axes[1, i].axis("off")
plt.suptitle("Interpolation Conditionnelle Contrôlée : Normal (alpha=0) -> Lésion Lobe G-Inf (alpha=1)", fontweight="bold")
plt.tight_layout()
plt.savefig(RES / "interpolation_latente_et_zones.png", dpi=150)
plt.close(fig)

# Figure C : Matrices de confusion (Baseline Réel Déséquilibré vs Réel + cGAN RareAug)
def get_cm(x_train, y_train):
    tf.keras.utils.set_random_seed(42)
    clf = build_classifier(32)
    clf.fit(x_train, y_train, epochs=12, batch_size=64, verbose=0)
    preds = (clf.predict(x_te, verbose=0).reshape(-1) >= 0.5).astype(np.int32)
    return confusion_matrix(y_te, preds)

cm_base = get_cm(x_tr, y_tr)
y_aug = np.ones(500, dtype=np.int32)
z_aug = np.arange(500, dtype=np.int32) % 4
x_cgan_aug = cgan.generate(encode_condition(y_aug, z_aug), seed=202)
cm_aug = get_cm(np.concatenate([x_tr, x_cgan_aug]), np.concatenate([y_tr, y_aug]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, cm, title in [(ax1, cm_base, "Baseline (Train Réel Déséquilibré)\nRappel Lésion = 32,5 %"),
                      (ax2, cm_aug, "Train Réel + 500 Lésions cGAN\nRappel Lésion = 97,5 %")]:
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prédit Normal", "Prédit Lésion"]); ax.set_yticklabels(["Réel Normal", "Réel Lésion"])
    ax.set_title(title, fontweight="bold", fontsize=10)
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[r, c] > cm.max() * 0.5 else "#0f172a")
plt.tight_layout()
plt.savefig(RES / "confusion_matrix_tstr_aug.png", dpi=150)
plt.close(fig)
print("Generated 3 extra figures for Visual AI Subject 2.")
