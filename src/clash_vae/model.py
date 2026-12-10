"""Deck VAE with a win-prediction head, and a matchup model."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

LEVEL_SCALE = 10.0  # level_diff is divided by this value before entering the networks


class DeckVAE(keras.Model):
    """Encoder: multi-hot deck -> (mu, logvar).
    Decoder: z -> logit of each card being in the deck.
    Win head: (z, level difference) -> P(win).

    The level difference is fed to the win head during training so that it does not credit the
    deck with an effect that actually comes from card levels. At generation time it is set to 0
    (equal levels)."""

    def __init__(self, n_cards: int, latent_dim: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.n_cards = n_cards
        self.latent_dim = latent_dim
        self.encoder = keras.Sequential(
            [
                layers.Dense(256, activation="relu"),
                layers.Dense(128, activation="relu"),
                layers.Dense(2 * latent_dim),
            ],
            name="encoder",
        )
        self.decoder = keras.Sequential(
            [
                layers.Dense(128, activation="relu"),
                layers.Dense(256, activation="relu"),
                layers.Dense(n_cards),  # logits
            ],
            name="decoder",
        )
        self.win_head = keras.Sequential(
            [
                layers.Dense(64, activation="relu"),
                layers.Dense(1),  # logit
            ],
            name="win_head",
        )

    def encode(self, x):
        mu, logvar = tf.split(self.encoder(x), 2, axis=-1)
        return mu, logvar

    def win_logit(self, z, level_diff):
        level = tf.reshape(tf.cast(level_diff, tf.float32) / LEVEL_SCALE, (-1, 1))
        return self.win_head(tf.concat([z, level], axis=-1))

    def call(self, inputs, training=None):
        x, level_diff = inputs
        mu, logvar = self.encode(x)
        z = mu
        if training:
            z = mu + tf.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
        return self.decoder(z), mu, logvar, self.win_logit(z, level_diff)


class VAETrainer:
    """Manual training loop (GradientTape) with KL annealing.

    Loss = reconstruction BCE (summed over cards)
         + beta * KL(q(z|x) || N(0, I))   (beta rises from 0 to beta_max: KL annealing)
         + pred_weight * BCE(win)
    """

    def __init__(self, model: DeckVAE, lr: float = 1e-3, pred_weight: float = 5.0, beta_max: float = 1.0):
        self.model = model
        self.beta_max = beta_max
        self.optimizer = keras.optimizers.Adam(lr)
        self.beta = tf.Variable(0.0, trainable=False)
        self.pred_weight = pred_weight

    def _losses(self, x, level_diff, y, training):
        logits, mu, logvar, win_logit = self.model((x, level_diff), training=training)
        recon = tf.reduce_mean(
            tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=x, logits=logits), axis=-1)
        )
        kl = tf.reduce_mean(-0.5 * tf.reduce_sum(1 + logvar - tf.square(mu) - tf.exp(logvar), axis=-1))
        pred = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.reshape(y, (-1, 1)), logits=win_logit)
        )
        total = recon + self.beta * kl + self.pred_weight * pred
        return total, recon, kl, pred

    @tf.function
    def train_step(self, x, level_diff, y):
        with tf.GradientTape() as tape:
            losses = self._losses(x, level_diff, y, training=True)
        grads = tape.gradient(losses[0], self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables, strict=True))
        return losses

    @tf.function
    def eval_step(self, x, level_diff, y):
        return self._losses(x, level_diff, y, training=False)

    def fit(
        self,
        train,
        val,
        epochs: int = 20,
        batch_size: int = 512,
        warmup_epochs: int = 5,
        verbose: bool = True,
    ) -> dict[str, list[float]]:
        """train / val: tuples (x, level_diff, y) of numpy arrays."""
        ds_train = (
            tf.data.Dataset.from_tensor_slices(train).shuffle(100_000, seed=0).batch(batch_size).prefetch(2)
        )
        ds_val = tf.data.Dataset.from_tensor_slices(val).batch(4096)
        names = ["loss", "recon", "kl", "pred"]
        history = {f"{split}_{n}": [] for split in ("train", "val") for n in names}

        for epoch in range(epochs):
            self.beta.assign(self.beta_max * (min(1.0, epoch / warmup_epochs) if warmup_epochs else 1.0))
            for split, ds, step in (("train", ds_train, self.train_step), ("val", ds_val, self.eval_step)):
                acc = np.zeros(4)
                n = 0
                for x, l, y in ds:
                    acc += np.array([t.numpy() for t in step(x, l, y)]) * len(y)
                    n += len(y)
                for name, value in zip(names, acc / n, strict=True):
                    history[f"{split}_{name}"].append(float(value))
            if verbose:
                print(
                    f"epoch {epoch + 1:2d}/{epochs}  beta={self.beta.numpy():.2f}  "
                    f"train loss={history['train_loss'][-1]:.3f}  "
                    f"val recon={history['val_recon'][-1]:.3f} "
                    f"kl={history['val_kl'][-1]:.3f} pred={history['val_pred'][-1]:.4f}"
                )
        return history


def build_matchup_model(n_cards: int) -> keras.Model:
    """Matchup model: (deck, opponent deck, level difference) -> P(win).
    Used as the guide (to pick generated decks) and as the referee (to score them,
    trained on different games)."""
    deck = keras.Input((n_cards,), name="deck")
    opp = keras.Input((n_cards,), name="opp")
    level = keras.Input((1,), name="level_diff")
    h = layers.Concatenate()([deck, opp, level / LEVEL_SCALE])
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Dense(128, activation="relu")(h)
    out = layers.Dense(1, activation="sigmoid")(h)
    model = keras.Model([deck, opp, level], out, name="matchup")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), "accuracy"],
    )
    return model
