"""
Chargement de PneumoniaMNIST (MedMNIST+) ou génération d'un fantôme radiographique
contrôlé hors-ligne (classe 0 = Normal, classe 1 = Opacité/Lésion localisée par masque).
"""
from __future__ import annotations
import pathlib
import numpy as np


def _make_chest_xray_sample(rng: np.random.Generator, label: int, zone: int, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Génère une image radiographique thoracique simplifiée 32x32 en niveaux de gris [0, 1] + masque de lésion."""
    yy, xx = np.mgrid[0:size, 0:size] / float(size - 1)
    # Silhouette thoracique + cage costale douce
    body = np.exp(-((xx - 0.5) ** 2) / 0.14 - ((yy - 0.52) ** 2) / 0.22)
    left_lung = np.exp(-((xx - 0.34) ** 2) / 0.018 - ((yy - 0.48) ** 2) / 0.055)
    right_lung = np.exp(-((xx - 0.66) ** 2) / 0.018 - ((yy - 0.48) ** 2) / 0.055)
    spine = 0.22 * np.exp(-((xx - 0.50) ** 2) / 0.003)
    ribs = 0.05 * np.sin(yy * 28.0 + rng.uniform(-0.4, 0.4)) * (left_lung + right_lung > 0.25)

    scale = rng.uniform(0.88, 1.08)
    img = np.clip(scale * (0.65 * body - 0.42 * (left_lung + right_lung) + spine + ribs), 0.0, 1.0)
    mask = np.zeros((size, size), dtype=np.float32)

    if label == 1:
        # Zones anatomiques contrôlées : 0=lobe gauche sup, 1=lobe gauche inf, 2=lobe droit sup, 3=lobe droit inf
        centers = [(0.34, 0.38), (0.35, 0.60), (0.66, 0.38), (0.65, 0.60)]
        cx, cy = centers[zone % 4]
        cx += rng.normal(0, 0.025)
        cy += rng.normal(0, 0.025)
        rx = rng.uniform(0.07, 0.12)
        ry = rng.uniform(0.08, 0.13)
        lesion = np.exp(-((xx - cx) ** 2) / (2 * rx ** 2) - ((yy - cy) ** 2) / (2 * ry ** 2))
        mask = (lesion > 0.35).astype(np.float32)
        opacity = rng.uniform(0.24, 0.42) * lesion
        img = np.clip(img + opacity, 0.0, 1.0)

    noise = rng.normal(0.0, 0.035, size=(size, size))
    img = np.clip(img + noise, 0.0, 1.0).astype(np.float32)
    return img[..., None], mask[..., None]


def load_or_create_medical_dataset(
    data_dir: str | pathlib.Path,
    size: int = 32,
    n_train_normal: int = 1200,
    n_train_rare: int = 300,
    n_val: int = 300,
    n_test: int = 400,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Charge `pneumoniamnist.npz` s'il est présent dans `data_dir` (téléchargé via download_medmnist.py),
    sinon construit et met en cache un jeu radiographique synthétique calibré avec classe rare (20 %)
    et masques de lésion contrôlés.
    """
    data_path = pathlib.Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    npz_official = data_path / "pneumoniamnist.npz"

    if npz_official.exists():
        from PIL import Image
        raw = np.load(npz_official)
        def _prep(imgs, lbls, max_n=None):
            lbls = lbls.reshape(-1).astype(np.int32)
            if max_n is not None and len(imgs) > max_n:
                imgs, lbls = imgs[:max_n], lbls[:max_n]
            resized = np.stack([
                np.asarray(Image.fromarray(im.squeeze()).resize((size, size)), dtype=np.float32) / 255.0
                for im in imgs
            ])[..., None]
            zones = (lbls * (np.arange(len(lbls)) % 4)).astype(np.int32)
            return resized, lbls, zones

        x_tr, y_tr, z_tr = _prep(raw["train_images"], raw["train_labels"], n_train_normal + n_train_rare)
        x_va, y_va, z_va = _prep(raw["val_images"], raw["val_labels"], n_val)
        x_te, y_te, z_te = _prep(raw["test_images"], raw["test_labels"], n_test)
        return {
            "source": np.array("PneumoniaMNIST_official"),
            "x_train": x_tr, "y_train": y_tr, "z_train": z_tr,
            "x_val": x_va, "y_val": y_va, "z_val": z_va,
            "x_test": x_te, "y_test": y_te, "z_test": z_te,
        }

    rng = np.random.default_rng(seed)

    def _build_split(n0: int, n1: int):
        xs, ys, zs, ms = [], [], [], []
        for _ in range(n0):
            im, mk = _make_chest_xray_sample(rng, 0, 0, size)
            xs.append(im); ys.append(0); zs.append(0); ms.append(mk)
        for k in range(n1):
            zone = k % 4
            im, mk = _make_chest_xray_sample(rng, 1, zone, size)
            xs.append(im); ys.append(1); zs.append(zone); ms.append(mk)
        idx = rng.permutation(len(xs))
        return (
            np.stack(xs)[idx],
            np.array(ys, dtype=np.int32)[idx],
            np.array(zs, dtype=np.int32)[idx],
            np.stack(ms)[idx],
        )

    x_tr, y_tr, z_tr, m_tr = _build_split(n_train_normal, n_train_rare)
    x_va, y_va, z_va, m_va = _build_split(int(n_val * 0.8), int(n_val * 0.2))
    x_te, y_te, z_te, m_te = _build_split(int(n_test * 0.8), int(n_test * 0.2))

    return {
        "source": np.array("Calibrated_ChestXRay_Controlled_Phantom"),
        "x_train": x_tr, "y_train": y_tr, "z_train": z_tr, "m_train": m_tr,
        "x_val": x_va, "y_val": y_va, "z_val": z_va, "m_val": m_va,
        "x_test": x_te, "y_test": y_te, "z_test": z_te, "m_test": m_te,
    }
