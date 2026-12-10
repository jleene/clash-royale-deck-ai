"""Loading the games dataset and encoding decks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cards import CARDS

P1_CARDS = [f"player1.card{i}.id" for i in range(1, 9)]
P2_CARDS = [f"player2.card{i}.id" for i in range(1, 9)]
COLUMNS = (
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

# Fixed card order: index i of a multi-hot vector always corresponds to CARD_IDS[i],
# whatever sample is loaded.
CARD_IDS = np.array(sorted(CARDS), dtype=np.int64)
N_CARDS = len(CARD_IDS)


@dataclass
class Games:
    """One row = one game, seen from player 1."""

    deck1: np.ndarray  # (n, N_CARDS) float32 multi-hot
    deck2: np.ndarray  # (n, N_CARDS)
    level_diff: np.ndarray  # (n,) total card levels, P1 - P2
    trophies: np.ndarray  # (n,) average trophies of the game
    win: np.ndarray  # (n,) 1 if P1 wins

    def __len__(self) -> int:
        return len(self.win)

    def subset(self, idx: np.ndarray) -> Games:
        return Games(
            self.deck1[idx], self.deck2[idx], self.level_diff[idx], self.trophies[idx], self.win[idx]
        )

    def both_sides(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Each game gives two examples (P1 vs P2 and P2 vs P1): this doubles the data and
        makes the models symmetric. Returns (deck, opp, level_diff, win)."""
        return (
            np.concatenate([self.deck1, self.deck2]),
            np.concatenate([self.deck2, self.deck1]),
            np.concatenate([self.level_diff, -self.level_diff]),
            np.concatenate([self.win, 1 - self.win]),
        )


def to_multihot(card_ids: np.ndarray) -> np.ndarray:
    """(n, 8) card ids -> (n, N_CARDS) multi-hot, vectorized."""
    pos = np.searchsorted(CARD_IDS, card_ids).clip(0, N_CARDS - 1)
    idx = np.where(CARD_IDS[pos] == card_ids, pos, -1)
    out = np.zeros((len(card_ids), N_CARDS), dtype=np.float32)
    rows = np.repeat(np.arange(len(card_ids)), card_ids.shape[1])
    flat = idx.ravel()
    keep = flat >= 0
    out[rows[keep], flat[keep]] = 1.0
    return out


def load_games(csv_path: str, n_games: int | None = None, seed: int = 42, offset: int = 0) -> Games:
    """Load the CSV (useful columns only) and draw a *random* sample from the whole file.

    Dropped: games with an unknown card, and games where a deck contains the same card twice
    (impossible in the game: those rows are corrupted, and player 1 is always marked as the loser).

    With the same seed, `offset` draws a second sample disjoint from the first
    (e.g. offset=n_games)."""
    df = pd.read_csv(csv_path, usecols=COLUMNS)
    df = df.dropna()
    ids = df[P1_CARDS + P2_CARDS].astype(np.int64)
    known = ids.isin(set(CARD_IDS.tolist())).all(axis=1).to_numpy()

    def _distinct(a: np.ndarray) -> np.ndarray:
        a = np.sort(a, axis=1)
        return (np.diff(a, axis=1) != 0).all(axis=1)

    distinct = _distinct(ids[P1_CARDS].to_numpy()) & _distinct(ids[P2_CARDS].to_numpy())
    df = df[known & distinct]
    df = df.sample(frac=1.0, random_state=seed)
    end = None if n_games is None else offset + n_games
    df = df.iloc[offset:end].reset_index(drop=True)

    return Games(
        deck1=to_multihot(df[P1_CARDS].to_numpy(np.int64)),
        deck2=to_multihot(df[P2_CARDS].to_numpy(np.int64)),
        level_diff=(df["player1.totalcard.level"] - df["player2.totalcard.level"]).to_numpy(np.float32),
        trophies=((df["player1.startingTrophies"] + df["player2.startingTrophies"]) / 2).to_numpy(np.float32),
        win=df["player_1_win"].to_numpy(np.float32),
    )


def split_games(games: Games, val: float = 0.1, test: float = 0.1, seed: int = 42):
    """Split by *game* (both views of a game stay in the same split, so nothing leaks)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(games))
    n_test, n_val = int(len(games) * test), int(len(games) * val)
    return (
        games.subset(perm[n_test + n_val :]),
        games.subset(perm[n_test : n_test + n_val]),
        games.subset(perm[:n_test]),
    )


def deck_ids(multihot_row: np.ndarray) -> list[int]:
    return [int(CARD_IDS[i]) for i in np.flatnonzero(multihot_row)]
