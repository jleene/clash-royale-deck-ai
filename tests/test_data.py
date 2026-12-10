import numpy as np

from clash_vae.cards import CARDS, card_name, card_type, elixir
from clash_vae.data import CARD_IDS, N_CARDS, deck_ids, load_games, split_games, to_multihot


def test_card_reference():
    assert N_CARDS == len(CARDS) == 102
    assert list(CARD_IDS) == sorted(CARD_IDS)
    assert card_name(26000021) == "Hog Rider"
    assert card_type(27000008) == "building"
    assert card_type(28000011) == "spell"
    assert all(1 <= elixir(c) <= 9 for c in CARDS)


def test_multihot_roundtrip():
    deck = np.array([[26000000, 26000021, 27000006, 28000008, 28000011, 26000030, 26000010, 26000038]])
    x = to_multihot(deck)
    assert x.shape == (1, N_CARDS)
    assert x.sum() == 8
    assert sorted(deck_ids(x[0])) == sorted(deck[0].tolist())


def test_multihot_ignores_unknown_cards():
    x = to_multihot(np.array([[26000000, 99_999_999]]))
    assert x.sum() == 1


def test_load_games_drops_corrupted_rows(games_csv):
    games = load_games(games_csv)
    assert len(games) == 400  # 20 decks with a duplicate + 1 unknown card are dropped
    assert (games.deck1.sum(1) == 8).all() and (games.deck2.sum(1) == 8).all()


def test_offset_gives_disjoint_samples(games_csv):
    a = load_games(games_csv, n_games=150, seed=1)
    b = load_games(games_csv, n_games=150, seed=1, offset=150)

    def keys(g):
        return {np.concatenate([r1, r2]).tobytes() for r1, r2 in zip(g.deck1, g.deck2, strict=True)}

    assert not keys(a) & keys(b)


def test_both_sides_is_symmetric(games_csv):
    games = load_games(games_csv, n_games=50)
    deck, opp, level, win = games.both_sides()
    n = len(games)
    assert np.array_equal(deck[:n], opp[n:]) and np.array_equal(opp[:n], deck[n:])
    assert np.array_equal(level[:n], -level[n:])
    assert np.array_equal(win[:n] + win[n:], np.ones(n))


def test_split_is_a_partition(games_csv):
    games = load_games(games_csv)
    train, val, test = split_games(games, val=0.1, test=0.2)
    assert len(train) + len(val) + len(test) == len(games)
    assert len(test) == int(0.2 * len(games))
