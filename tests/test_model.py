import numpy as np
import pytest

from clash_vae import generate as gen
from clash_vae.data import N_CARDS, to_multihot
from clash_vae.model import DeckVAE, VAETrainer, build_matchup_model


@pytest.fixture(scope="module")
def decks():
    rng = np.random.default_rng(0)
    from clash_vae.data import CARD_IDS

    return to_multihot(np.stack([rng.choice(CARD_IDS, 8, replace=False) for _ in range(256)]))


@pytest.fixture(scope="module")
def trained_vae(decks):
    vae = DeckVAE(N_CARDS, latent_dim=4)
    level = np.zeros(len(decks), np.float32)
    win = (np.arange(len(decks)) % 2).astype(np.float32)
    history = VAETrainer(vae).fit(
        (decks, level, win),
        (decks[:64], level[:64], win[:64]),
        epochs=2,
        batch_size=64,
        warmup_epochs=1,
        verbose=False,
    )
    return vae, history


def test_vae_forward_shapes(decks):
    vae = DeckVAE(N_CARDS, latent_dim=4)
    logits, mu, logvar, win = vae((decks[:10], np.zeros(10, np.float32)))
    assert logits.shape == (10, N_CARDS)
    assert mu.shape == logvar.shape == (10, 4)
    assert win.shape == (10, 1)


def test_trainer_records_finite_losses(trained_vae):
    _, history = trained_vae
    assert len(history["train_loss"]) == 2
    assert all(np.isfinite(v) for values in history.values() for v in values)


def test_decoded_decks_have_8_cards(trained_vae):
    vae, _ = trained_vae
    decks = gen.decode_top8(vae, np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32))
    assert (decks.sum(1) == 8).all()
    assert len(gen.sample_prior(vae, 50)) <= 50


def test_optimize_latent_shape(trained_vae):
    vae, _ = trained_vae
    assert gen.optimize_latent(vae, n_starts=8, steps=3).shape == (8, 4)


def test_meta_win_rate_is_a_probability(decks):
    matchup = build_matchup_model(N_CARDS)
    scores = gen.meta_win_rate(matchup, decks[:5], decks[100:120], chunk=2)
    assert scores.shape == (5,)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_select_diverse_respects_jaccard(decks):
    scores = np.arange(len(decks), dtype=float)
    chosen = gen.select_diverse(decks, scores, k=5, max_jaccard=0.3)
    sets = [set(np.flatnonzero(decks[i])) for i in chosen]
    assert len(chosen) == 5
    assert chosen[0] == len(decks) - 1  # the best score is always kept
    for i, a in enumerate(sets):
        for b in sets[i + 1 :]:
            assert len(a & b) / len(a | b) < 0.3


def test_deck_frequency(decks):
    real = np.concatenate([decks[:3], decks[:1]])
    assert gen.deck_frequency(decks[:4], real).tolist() == [2, 1, 1, 0]


def test_describe_table(decks):
    table = gen.describe(decks[:2], score=np.array([0.5, 0.6]))
    assert list(table.columns) == ["cards", "avg elixir", "spells", "buildings", "score"]
    assert table["cards"].str.count(",").eq(7).all()
