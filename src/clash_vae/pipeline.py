"""Full pipeline: training, saving, and generating decks from a models folder.

A models folder contains:
- ``vae.weights.h5``   : weights of the DeckVAE;
- ``guide.keras``      : matchup model used to filter generated decks;
- ``opponents.npy``    : sample of real decks (the "meta") against which a deck is scored;
- ``config.json``      : hyperparameters and training metrics.

With this folder, generation works without the dataset.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from . import generate as gen
from .data import N_CARDS, Games, load_games, split_games
from .model import DeckVAE, VAETrainer, build_matchup_model


@dataclass
class TrainConfig:
    n_games: int | None = 300_000
    latent_dim: int = 16
    beta_max: float = 1.0
    vae_epochs: int = 20
    warmup_epochs: int = 5
    matchup_epochs: int = 10
    batch_size: int = 512
    n_opponents: int = 2_000
    seed: int = 42


@dataclass
class Bundle:
    vae: DeckVAE
    guide: tf.keras.Model
    opponents: np.ndarray
    config: dict


def train_matchup(train: Games, val: Games, epochs: int = 10, verbose: int = 0) -> tf.keras.Model:
    """Train a (deck, opponent deck, level difference) -> P(win) model."""
    D, O, L, Y = train.both_sides()
    Dv, Ov, Lv, Yv = val.both_sides()
    model = build_matchup_model(N_CARDS)
    model.fit(
        [D, O, L[:, None]],
        Y,
        validation_data=([Dv, Ov, Lv[:, None]], Yv),
        epochs=epochs,
        batch_size=1024,
        verbose=verbose,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=2, restore_best_weights=True
            )
        ],
    )
    return model


def train_vae(train: Games, val: Games, cfg: TrainConfig, verbose: bool = False):
    """Train the DeckVAE. Returns (model, loss history)."""
    D, _, L, Y = train.both_sides()
    Dv, _, Lv, Yv = val.both_sides()
    vae = DeckVAE(N_CARDS, latent_dim=cfg.latent_dim)
    trainer = VAETrainer(vae, beta_max=cfg.beta_max)
    history = trainer.fit(
        (D, L, Y),
        (Dv, Lv, Yv),
        epochs=cfg.vae_epochs,
        batch_size=cfg.batch_size,
        warmup_epochs=cfg.warmup_epochs,
        verbose=verbose,
    )
    return vae, history


def train_all(
    csv_path: str | Path, out_dir: str | Path, cfg: TrainConfig | None = None, verbose: bool = True
) -> dict:
    """Load the data, train the guide and the VAE, then save everything to out_dir."""
    cfg = cfg or TrainConfig()
    tf.keras.utils.set_random_seed(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    log = print if verbose else (lambda *a, **k: None)
    games = load_games(str(csv_path), n_games=cfg.n_games, seed=cfg.seed)
    train, val, test = split_games(games, seed=cfg.seed)
    log(f"{len(games):,} games loaded (train {len(train):,} / val {len(val):,} / test {len(test):,})")

    log("Training the matchup model (guide)...")
    guide = train_matchup(train, val, epochs=cfg.matchup_epochs)
    Dt, Ot, Lt, Yt = test.both_sides()
    guide_auc = roc_auc_score(Yt, guide.predict([Dt, Ot, Lt[:, None]], batch_size=8192, verbose=0).ravel())
    log(f"  Guide test AUC: {guide_auc:.3f}")

    log("Training the VAE...")
    vae, history = train_vae(train, val, cfg, verbose=verbose)
    recon = gen.decode_top8(vae, vae.encode(Dt)[0].numpy())
    recall8 = float((recon * Dt).sum(1).mean() / 8)
    log(f"  Test recall@8: {recall8:.1%}")

    rng = np.random.default_rng(cfg.seed)
    opponents = Dt[rng.choice(len(Dt), min(cfg.n_opponents, len(Dt)), replace=False)]

    vae.save_weights(out / "vae.weights.h5")
    guide.save(out / "guide.keras")
    np.save(out / "opponents.npy", opponents.astype(np.uint8))
    metrics = {
        "guide_auc_test": round(float(guide_auc), 4),
        "vae_recall8_test": round(recall8, 4),
        "vae_val_recon": round(history["val_recon"][-1], 4),
        "vae_val_kl": round(history["val_kl"][-1], 4),
    }
    (out / "config.json").write_text(json.dumps({"train": asdict(cfg), "metrics": metrics}, indent=2))
    log(f"Models saved to {out}/")
    return metrics


def load_bundle(model_dir: str | Path) -> Bundle:
    """Reload a folder produced by train_all."""
    d = Path(model_dir)
    config = json.loads((d / "config.json").read_text())
    vae = DeckVAE(N_CARDS, latent_dim=config["train"]["latent_dim"])
    vae((np.zeros((1, N_CARDS), np.float32), np.zeros((1,), np.float32)))  # builds the weights
    vae.load_weights(d / "vae.weights.h5")
    guide = tf.keras.models.load_model(d / "guide.keras")
    opponents = np.load(d / "opponents.npy").astype(np.float32)
    return Bundle(vae, guide, opponents, config)


def generate_decks(
    bundle: Bundle,
    n_decks: int = 5,
    n_candidates: int = 20_000,
    n_opponents: int = 500,
    max_jaccard: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate decks: sample the VAE prior, score each deck with the guide against n_opponents
    meta decks, then pick the n_decks best decks that are different from each other."""
    candidates = gen.sample_prior(bundle.vae, n_candidates, seed=seed)
    opponents = bundle.opponents[:n_opponents]
    scores = gen.meta_win_rate(bundle.guide, candidates, opponents)
    best = gen.select_diverse(candidates, scores, k=n_decks, max_jaccard=max_jaccard)
    return gen.describe(candidates[best], **{"predicted win rate": np.round(scores[best], 3)})
