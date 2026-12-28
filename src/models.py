"""
Modèles génératifs contrôlés (Sujet 2 — Images médicales synthétiques) :
1. CVAE (Conditional Variational Autoencoder) conditionné par vecteur (classe + zone de lésion)
2. cGAN (Conditional DCGAN) conditionné par vecteur (classe + zone de lésion)
3. Classifieur CNN léger d'évaluation (Baseline réelle vs TSTR vs Augmentation de la classe rare)
"""
from __future__ import annotations
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def encode_condition(labels: np.ndarray, zones: np.ndarray | None = None, n_zones: int = 4) -> np.ndarray:
    """Construit le vecteur de conditionnement c = [classe_one_hot(2), zone_lesion_one_hot(4)] de taille 6."""
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    if zones is None:
        z = np.zeros_like(y)
    else:
        z = np.asarray(zones, dtype=np.int32).reshape(-1) % n_zones
    c_cls = np.eye(2, dtype=np.float32)[y]
    c_zon = np.eye(n_zones, dtype=np.float32)[z] * (y[:, None] == 1).astype(np.float32)
    return np.concatenate([c_cls, c_zon], axis=1)


class Sampling(layers.Layer):
    """Astuce de reparamétrisation : z = mu + exp(0.5 * log_var) * eps."""
    def call(self, inputs):
        mu, log_var = inputs
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * log_var) * eps


class ConditionalVAE(keras.Model):
    """CVAE compact optimisant -ELBO = BCE/MSE(x_hat, x) + beta * KL(q(z|x,c) || N(0,I))."""
    def __init__(self, img_size: int = 32, cond_dim: int = 6, latent_dim: int = 24, beta: float = 0.5):
        super().__init__()
        self.img_size = img_size
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.beta = beta

        # Encodeur q(z | x, c)
        img_in = keras.Input(shape=(img_size, img_size, 1))
        cond_in = keras.Input(shape=(cond_dim,))
        cond_map = layers.Dense(img_size * img_size, activation="relu")(cond_in)
        cond_map = layers.Reshape((img_size, img_size, 1))(cond_map)
        x = layers.Concatenate()([img_in, cond_map])
        x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        mu = layers.Dense(latent_dim, name="z_mean")(x)
        log_var = layers.Dense(latent_dim, name="z_log_var")(x)
        z = Sampling()([mu, log_var])
        self.encoder = keras.Model([img_in, cond_in], [mu, log_var, z], name="cvae_encoder")

        # Décodeur p(x | z, c)
        z_in = keras.Input(shape=(latent_dim,))
        c_in = keras.Input(shape=(cond_dim,))
        d = layers.Concatenate()([z_in, c_in])
        h0 = img_size // 4
        d = layers.Dense(h0 * h0 * 64, activation="relu")(d)
        d = layers.Reshape((h0, h0, 64))(d)
        d = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(d)
        d = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(d)
        out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(d)
        self.decoder = keras.Model([z_in, c_in], out, name="cvae_decoder")

        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def train_step(self, data):
        imgs, conds = data
        with tf.GradientTape() as tape:
            mu, log_var, z = self.encoder([imgs, conds], training=True)
            recon = self.decoder([z, conds], training=True)
            recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(imgs - recon), axis=(1, 2, 3)))
            kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1.0 + log_var - tf.square(mu) - tf.exp(log_var), axis=1))
            total_loss = recon_loss + self.beta * kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def generate(self, conds: np.ndarray, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.normal(0.0, 1.0, size=(len(conds), self.latent_dim)).astype(np.float32)
        return self.decoder.predict([z, conds], verbose=0)


class ConditionalGAN:
    """cGAN convolutif conditionné par classe et zone anatomique."""
    def __init__(self, img_size: int = 32, cond_dim: int = 6, latent_dim: int = 24, lr: float = 2e-4):
        self.img_size = img_size
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        h0 = img_size // 4

        # Générateur G(z, c)
        z_in = keras.Input(shape=(latent_dim,))
        c_in = keras.Input(shape=(cond_dim,))
        g = layers.Concatenate()([z_in, c_in])
        g = layers.Dense(h0 * h0 * 64, use_bias=False)(g)
        g = layers.BatchNormalization()(g)
        g = layers.LeakyReLU(0.2)(g)
        g = layers.Reshape((h0, h0, 64))(g)
        g = layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(g)
        g = layers.BatchNormalization()(g)
        g = layers.LeakyReLU(0.2)(g)
        g = layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False)(g)
        g = layers.BatchNormalization()(g)
        g = layers.LeakyReLU(0.2)(g)
        g_out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(g)
        self.generator = keras.Model([z_in, c_in], g_out, name="cgan_generator")

        # Discriminateur D(x, c)
        img_in = keras.Input(shape=(img_size, img_size, 1))
        dc_in = keras.Input(shape=(cond_dim,))
        cmap = layers.Dense(img_size * img_size)(dc_in)
        cmap = layers.Reshape((img_size, img_size, 1))(cmap)
        d = layers.Concatenate()([img_in, cmap])
        d = layers.Conv2D(32, 4, strides=2, padding="same")(d)
        d = layers.LeakyReLU(0.2)(d)
        d = layers.Dropout(0.25)(d)
        d = layers.Conv2D(64, 4, strides=2, padding="same")(d)
        d = layers.LeakyReLU(0.2)(d)
        d = layers.Dropout(0.25)(d)
        d = layers.Flatten()(d)
        d_out = layers.Dense(1, activation="sigmoid")(d)
        self.discriminator = keras.Model([img_in, dc_in], d_out, name="cgan_discriminator")

        self.g_opt = keras.optimizers.Adam(lr, beta_1=0.5)
        self.d_opt = keras.optimizers.Adam(lr, beta_1=0.5)
        self.bce = keras.losses.BinaryCrossentropy()

    @tf.function
    def _train_batch(self, real_imgs, conds):
        bs = tf.shape(real_imgs)[0]
        noise = tf.random.normal((bs, self.latent_dim))
        with tf.GradientTape() as d_tape, tf.GradientTape() as g_tape:
            fake_imgs = self.generator([noise, conds], training=True)
            real_pred = self.discriminator([real_imgs, conds], training=True)
            fake_pred = self.discriminator([fake_imgs, conds], training=True)
            real_targets = tf.ones_like(real_pred) * 0.9  # Label smoothing
            fake_targets = tf.zeros_like(fake_pred)
            d_loss = 0.5 * (self.bce(real_targets, real_pred) + self.bce(fake_targets, fake_pred))
            g_loss = self.bce(tf.ones_like(fake_pred), fake_pred)
        d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_weights)
        g_grads = g_tape.gradient(g_loss, self.generator.trainable_weights)
        self.d_opt.apply_gradients(zip(d_grads, self.discriminator.trainable_weights))
        self.g_opt.apply_gradients(zip(g_grads, self.generator.trainable_weights))
        return d_loss, g_loss

    def fit(self, x_train: np.ndarray, c_train: np.ndarray, epochs: int = 30, batch_size: int = 64) -> dict[str, list[float]]:
        ds = tf.data.Dataset.from_tensor_slices((x_train, c_train)).shuffle(len(x_train), seed=42).batch(batch_size)
        hist = {"d_loss": [], "g_loss": []}
        for _ in range(epochs):
            dl_ep, gl_ep = [], []
            for xb, cb in ds:
                dl, gl = self._train_batch(xb, cb)
                dl_ep.append(float(dl))
                gl_ep.append(float(gl))
            hist["d_loss"].append(float(np.mean(dl_ep)))
            hist["g_loss"].append(float(np.mean(gl_ep)))
        return hist

    def generate(self, conds: np.ndarray, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.normal(0.0, 1.0, size=(len(conds), self.latent_dim)).astype(np.float32)
        return self.generator.predict([z, conds], verbose=0)


def build_classifier(img_size: int = 32) -> keras.Model:
    """Classifieur CNN médical (Normal vs Lésion/Pneumonie) pour TSTR et test d'augmentation classe rare."""
    model = keras.Sequential([
        layers.Input(shape=(img_size, img_size, 1)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model
