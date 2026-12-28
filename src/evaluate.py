"""
Pipeline complet d'entraînement et d'évaluation quantitative/visuelle (Sujet 2) :
1. Entraînement CVAE & cGAN sur le jeu déséquilibré (classe rare = 20 %).
2. TSTR (Train on Synthetic, Test on Real) : entraîner un CNN uniquement sur images synthétiques, tester sur réel.
3. Augmentation de la classe rare (ajout d'images synthétiques UNIQUEMENT au train réel, test sur réel intact).
4. Contrôle anti-mémorisation : distance L2 minimale au plus proche voisin du train réel vs distance réelle train-test.
5. Sauvegarde des grilles visuelles (avec mention obligatoire "SYNTHÉTIQUE"), courbes et tableau Markdown/JSON.
"""
from __future__ import annotations
import json
import pathlib
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.dataset import load_or_create_medical_dataset
from src.models import ConditionalGAN, ConditionalVAE, build_classifier, encode_condition


def eval_classifier(x_tr, y_tr, x_te, y_te, img_size: int = 32, epochs: int = 12) -> dict[str, float]:
    tf.keras.utils.set_random_seed(42)
    clf = build_classifier(img_size)
    clf.fit(x_tr, y_tr, epochs=epochs, batch_size=64, verbose=0)
    probs = clf.predict(x_te, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(np.int32)
    return {
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "precision_rare": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall_rare": round(float(recall_score(y_te, preds, zero_division=0)), 4),
        "f1_rare": round(float(f1_score(y_te, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
    }


def nearest_neighbor_l2(queries: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Calcule pour chaque image générée sa distance L2 minimale par pixel au jeu d'entraînement réel."""
    q = queries.reshape(len(queries), -1)
    r = refs.reshape(len(refs), -1)
    # ||q - r||^2 = ||q||^2 + ||r||^2 - 2 q.r^T
    q2 = np.sum(q * q, axis=1, keepdims=True)
    r2 = np.sum(r * r, axis=1, keepdims=True).T
    d2 = np.maximum(q2 + r2 - 2.0 * (q @ r.T), 0.0)
    return np.sqrt(np.min(d2, axis=1) / q.shape[1])


def run_all(project_root: str | pathlib.Path) -> dict:
    root = pathlib.Path(project_root)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = results_dir / "weights"
    models_dir.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)
    data = load_or_create_medical_dataset(root / "data", size=32, n_train_normal=800, n_train_rare=160, n_val=240, n_test=400)
    x_tr, y_tr, z_tr = data["x_train"], data["y_train"], data["z_train"]
    x_te, y_te = data["x_test"], data["y_test"]
    c_tr = encode_condition(y_tr, z_tr)

    # 1. Entraînement CVAE
    t0 = time.time()
    cvae = ConditionalVAE(img_size=32, cond_dim=6, latent_dim=24, beta=0.4)
    cvae.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    ds_cvae = tf.data.Dataset.from_tensor_slices((x_tr, c_tr)).shuffle(len(x_tr), seed=42).batch(64)
    hist_cvae = cvae.fit(ds_cvae, epochs=22, verbose=0)
    cvae_time = round(time.time() - t0, 2)
    cvae.decoder.save(models_dir / "cvae_decoder.keras")

    # 2. Entraînement cGAN
    t0 = time.time()
    cgan = ConditionalGAN(img_size=32, cond_dim=6, latent_dim=24, lr=3e-4)
    hist_cgan = cgan.fit(x_tr, c_tr, epochs=28, batch_size=64)
    cgan_time = round(time.time() - t0, 2)
    cgan.generator.save(models_dir / "cgan_generator.keras")

    # 3. Génération d'échantillons synthétiques équilibrés pour TSTR (1000 images : 500 classe 0, 500 classe 1)
    y_syn_tstr = np.array([0] * 500 + [1] * 500, dtype=np.int32)
    z_syn_tstr = np.arange(1000, dtype=np.int32) % 4
    c_syn_tstr = encode_condition(y_syn_tstr, z_syn_tstr)
    x_cvae_tstr = cvae.generate(c_syn_tstr, seed=101)
    x_cgan_tstr = cgan.generate(c_syn_tstr, seed=102)

    # 4. Génération d'images synthétiques de la CLASSE RARE (classe 1) ajoutées UNIQUEMENT au train
    n_aug = 500
    y_aug = np.ones(n_aug, dtype=np.int32)
    z_aug = np.arange(n_aug, dtype=np.int32) % 4
    c_aug = encode_condition(y_aug, z_aug)
    x_cvae_aug = cvae.generate(c_aug, seed=201)
    x_cgan_aug = cgan.generate(c_aug, seed=202)

    metrics = {
        "dataset_source": str(data["source"]),
        "train_distribution": {"normal_0": int(np.sum(y_tr == 0)), "rare_lesion_1": int(np.sum(y_tr == 1))},
        "test_distribution": {"normal_0": int(np.sum(y_te == 0)), "rare_lesion_1": int(np.sum(y_te == 1))},
        "training_time_sec": {"CVAE": cvae_time, "cGAN": cgan_time},
        "classifiers": {
            "Baseline_Real_Imbalanced": eval_classifier(x_tr, y_tr, x_te, y_te),
            "TSTR_CVAE_Only": eval_classifier(x_cvae_tstr, y_syn_tstr, x_te, y_te),
            "TSTR_cGAN_Only": eval_classifier(x_cgan_tstr, y_syn_tstr, x_te, y_te),
            "Real_Plus_CVAE_RareAug": eval_classifier(
                np.concatenate([x_tr, x_cvae_aug]), np.concatenate([y_tr, y_aug]), x_te, y_te
            ),
            "Real_Plus_cGAN_RareAug": eval_classifier(
                np.concatenate([x_tr, x_cgan_aug]), np.concatenate([y_tr, y_aug]), x_te, y_te
            ),
        },
    }

    # 5. Vérification anti-mémorisation (distance RMSE pixel au plus proche voisin du train réel)
    nn_real_test = nearest_neighbor_l2(x_te[:200], x_tr)
    nn_cvae = nearest_neighbor_l2(x_cvae_aug[:200], x_tr)
    nn_cgan = nearest_neighbor_l2(x_cgan_aug[:200], x_tr)
    metrics["memorization_check_rmse"] = {
        "real_test_vs_train_mean": round(float(np.mean(nn_real_test)), 4),
        "real_test_vs_train_min": round(float(np.min(nn_real_test)), 4),
        "cvae_vs_train_mean": round(float(np.mean(nn_cvae)), 4),
        "cvae_vs_train_min": round(float(np.min(nn_cvae)), 4),
        "cgan_vs_train_mean": round(float(np.mean(nn_cgan)), 4),
        "cgan_vs_train_min": round(float(np.min(nn_cgan)), 4),
        "exact_copy_detected": bool(np.min(nn_cvae) < 1e-3 or np.min(nn_cgan) < 1e-3),
    }

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figure 1 : Grille comparative Réel vs CVAE vs cGAN (marquée SYNTHÉTIQUE)
    fig, axes = plt.subplots(3, 5, figsize=(11, 6.8))
    zone_names = ["Normal", "Lésion G-Sup", "Lésion G-Inf", "Lésion D-Sup", "Lésion D-Inf"]
    cond_demo = encode_condition(np.array([0, 1, 1, 1, 1]), np.array([0, 0, 1, 2, 3]))
    cvae_demo = cvae.generate(cond_demo, seed=7)
    cgan_demo = cgan.generate(cond_demo, seed=7)
    real_idxs = [int(np.where(y_tr == 0)[0][0])] + [
        int(np.where((y_tr == 1) & (z_tr == z))[0][0]) for z in range(4)
    ]
    for col in range(5):
        axes[0, col].imshow(x_tr[real_idxs[col], :, :, 0], cmap="bone", vmin=0, vmax=1)
        axes[0, col].set_title(f"RÉEL • {zone_names[col]}", fontsize=9)
        axes[1, col].imshow(cvae_demo[col, :, :, 0], cmap="bone", vmin=0, vmax=1)
        axes[1, col].set_title(f"SYNTHÉTIQUE (CVAE)\n{zone_names[col]}", fontsize=8.5, color="#0369a1")
        axes[2, col].imshow(cgan_demo[col, :, :, 0], cmap="bone", vmin=0, vmax=1)
        axes[2, col].set_title(f"SYNTHÉTIQUE (cGAN)\n{zone_names[col]}", fontsize=8.5, color="#047857")
        for row in range(3):
            axes[row, col].axis("off")
    plt.suptitle("Génération Médicale Contrôlée par Classe & Zone — Mention obligatoire « SYNTHÉTIQUE »", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / "grille_comparative_cvae_cgan.png", dpi=150)
    plt.close(fig)

    # Figure 2 : Performances F1 Classe Rare & ROC-AUC + Histogramme Anti-Mémorisation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    names = ["Baseline\nRéel", "TSTR\nCVAE", "TSTR\ncGAN", "Réel +\nCVAE Aug", "Réel +\ncGAN Aug"]
    keys = ["Baseline_Real_Imbalanced", "TSTR_CVAE_Only", "TSTR_cGAN_Only", "Real_Plus_CVAE_RareAug", "Real_Plus_cGAN_RareAug"]
    f1s = [metrics["classifiers"][k]["f1_rare"] for k in keys]
    aucs = [metrics["classifiers"][k]["roc_auc"] for k in keys]
    xpos = np.arange(len(names))
    ax1.bar(xpos - 0.18, f1s, width=0.35, label="F1 Classe Rare (Lésion)", color="#0284c7")
    ax1.bar(xpos + 0.18, aucs, width=0.35, label="ROC-AUC", color="#10b981")
    ax1.set_xticks(xpos); ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 1.08); ax1.set_title("Utilité Clinique Simulée (TSTR & Augmentation)")
    ax1.legend(fontsize=8.5); ax1.grid(axis="y", alpha=0.3)

    ax2.hist(nn_real_test, bins=18, alpha=0.55, label="Test Réel vs Train Réel", color="#64748b")
    ax2.hist(nn_cvae, bins=18, alpha=0.55, label="CVAE vs Train Réel", color="#0284c7")
    ax2.hist(nn_cgan, bins=18, alpha=0.55, label="cGAN vs Train Réel", color="#10b981")
    ax2.axvline(0.0, color="red", linestyle="--", linewidth=1, label="Copie exacte (0.0)")
    ax2.set_xlabel("Distance RMSE au plus proche voisin d'entraînement")
    ax2.set_ylabel("Nombre d'images")
    ax2.set_title("Contrôle Anti-Mémorisation (Aucune copie d'entraînement)")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "evaluation_tstr_et_memorisation.png", dpi=150)
    plt.close(fig)

    return metrics


if __name__ == "__main__":
    root_dir = pathlib.Path(__file__).resolve().parents[1]
    res = run_all(root_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
