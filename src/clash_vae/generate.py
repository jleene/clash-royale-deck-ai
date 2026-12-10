"""Deck generation in the latent space, and deck scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf

from .cards import card_name, card_type, elixir
from .data import N_CARDS, deck_ids
from .model import DeckVAE


def decode_top8(model: DeckVAE, z: np.ndarray) -> np.ndarray:
    """z -> multi-hot decks of 8 cards (the 8 most likely cards)."""
    logits = model.decoder(z).numpy()
    top = np.argsort(-logits, axis=1)[:, :8]
    decks = np.zeros((len(z), N_CARDS), dtype=np.float32)
    np.put_along_axis(decks, top, 1.0, axis=1)
    return decks


def optimize_latent(
    model: DeckVAE,
    n_starts: int = 512,
    steps: int = 200,
    prior_weight: float = 1.0,
    lr: float = 0.05,
    seed: int = 0,
) -> np.ndarray:
    """Gradient ascent in the latent space to maximize P(win | z, equal levels).

    The term prior_weight * ||z||² / 2 (log-density of the N(0, I) prior) keeps z out of regions
    never seen during training, where the win head extrapolates arbitrarily."""
    z = tf.Variable(tf.random.stateless_normal((n_starts, model.latent_dim), seed=(seed, 0)))
    opt = tf.keras.optimizers.Adam(lr)
    zero = tf.zeros((n_starts,))
    for _ in range(steps):
        with tf.GradientTape() as tape:
            logit = tf.squeeze(model.win_logit(z, zero), -1)
            loss = -tf.reduce_mean(logit) + prior_weight * 0.5 * tf.reduce_mean(
                tf.reduce_sum(tf.square(z), axis=-1)
            )
        opt.apply_gradients([(tape.gradient(loss, z), z)])
    return z.numpy()


def sample_prior(model: DeckVAE, n: int, seed: int = 0) -> np.ndarray:
    """Draw n points z ~ N(0, I), decode them, and return the distinct decks."""
    z = np.random.default_rng(seed).standard_normal((n, model.latent_dim)).astype(np.float32)
    return np.unique(decode_top8(model, z), axis=0)


def vae_win_prob(model: DeckVAE, decks: np.ndarray) -> np.ndarray:
    """Win probability estimated by the VAE for a *real* deck: the deck is re-encoded (mu)
    rather than reading the value at the starting point z."""
    mu, _ = model.encode(decks)
    return tf.sigmoid(model.win_logit(mu, tf.zeros((len(decks),)))).numpy().ravel()


def meta_win_rate(matchup, decks: np.ndarray, opponents: np.ndarray, chunk: int = 32) -> np.ndarray:
    """Average win rate predicted by a matchup model, at equal levels, against a sample of
    decks that were actually played (the "meta")."""
    n_opp = len(opponents)
    out = []
    for start in range(0, len(decks), chunk):
        d = decks[start : start + chunk]
        p = matchup(
            [
                np.repeat(d, n_opp, 0),
                np.tile(opponents, (len(d), 1)),
                np.zeros((len(d) * n_opp, 1), np.float32),
            ],
            training=False,
        )
        out.append(p.numpy().reshape(len(d), n_opp).mean(1))
    return np.concatenate(out)


def select_diverse(decks: np.ndarray, scores: np.ndarray, k: int, max_jaccard: float = 0.5) -> list[int]:
    """Indices of the k best decks that are pairwise different (Jaccard < max_jaccard)."""
    chosen: list[int] = []
    chosen_sets: list[frozenset[int]] = []
    for i in np.argsort(-scores):
        cards = frozenset(np.flatnonzero(decks[i]).tolist())
        if all(len(cards & other) / len(cards | other) < max_jaccard for other in chosen_sets):
            chosen.append(int(i))
            chosen_sets.append(cards)
            if len(chosen) == k:
                break
    return chosen


def describe(decks: np.ndarray, **columns) -> pd.DataFrame:
    """Readable table: cards, average elixir cost, number of spells / buildings."""
    rows = []
    for i, d in enumerate(decks):
        ids = deck_ids(d)
        rows.append(
            {
                "cards": ", ".join(sorted(card_name(c) for c in ids)),
                "avg elixir": round(np.mean([elixir(c) for c in ids]), 2),
                "spells": sum(card_type(c) == "spell" for c in ids),
                "buildings": sum(card_type(c) == "building" for c in ids),
                **{k: v[i] for k, v in columns.items()},
            }
        )
    return pd.DataFrame(rows)


def deck_frequency(decks: np.ndarray, real_decks: np.ndarray) -> np.ndarray:
    """Number of times each deck appears exactly among the real decks."""
    keys = pd.Series([d.tobytes() for d in real_decks.astype(np.uint8)]).value_counts()
    return np.array([keys.get(d.astype(np.uint8).tobytes(), 0) for d in decks])
