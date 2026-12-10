import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import pytest

from clash_vae.data import CARD_IDS, P1_CARDS, P2_CARDS


def make_games_csv(path, n_games: int = 400, n_corrupted: int = 20, seed: int = 0):
    """Small CSV in the format of the real dataset: n_games valid games, plus corrupted rows
    (duplicate card) and one row with an unknown card."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_games):
        d1, d2 = rng.choice(CARD_IDS, 8, replace=False), rng.choice(CARD_IDS, 8, replace=False)
        lv1, lv2 = rng.integers(70, 105, size=2)
        rows.append([*d1, *d2, lv1, lv2, 5000, 5000, int(rng.random() < 0.5)])
    for _ in range(n_corrupted):
        d1 = rng.choice(CARD_IDS, 8, replace=False)
        d1[1] = d1[0]  # duplicate card
        d2 = rng.choice(CARD_IDS, 8, replace=False)
        rows.append([*d1, *d2, 100, 100, 5000, 5000, 0])
    unknown = rng.choice(CARD_IDS, 16, replace=False)
    unknown[0] = 99_999_999
    rows.append([*unknown, 100, 100, 5000, 5000, 1])

    cols = (
        P1_CARDS
        + P2_CARDS
        + [
            "player1.totalcard.level",
            "player2.totalcard.level",
            "player1.startingTrophies",
            "player2.startingTrophies",
            "player_1_win",
        ]
    )
    df = pd.DataFrame(rows, columns=cols)
    df.insert(0, "arena.id", 54000050)  # unused column, as in the real file
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def games_csv(tmp_path):
    return make_games_csv(tmp_path / "games.csv")
