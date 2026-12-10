"""Command line interface.

clash-vae train --data data/dataset_clash_royal.csv --out models/
clash-vae generate --models models/ -n 5
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clash-vae", description="Clash Royale deck generation with a VAE.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train the VAE and the matchup model")
    p_train.add_argument("--data", default="data/dataset_clash_royal.csv", help="games CSV")
    p_train.add_argument("--out", default="models", help="output folder for the models")
    p_train.add_argument("--n-games", type=int, default=300_000, help="sample size (0 = everything)")
    p_train.add_argument("--epochs", type=int, default=20, help="VAE epochs")
    p_train.add_argument("--seed", type=int, default=42)

    p_gen = sub.add_parser("generate", help="generate decks from a models folder")
    p_gen.add_argument("--models", default="models", help="folder produced by `train`")
    p_gen.add_argument("-n", "--n-decks", type=int, default=5)
    p_gen.add_argument("--candidates", type=int, default=20_000, help="number of samples drawn from the VAE")
    p_gen.add_argument("--opponents", type=int, default=500, help="opponent decks used for scoring")
    p_gen.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    from .pipeline import TrainConfig, generate_decks, load_bundle, train_all

    if args.command == "train":
        if not os.path.exists(args.data):
            print(
                f"File not found: {args.data} (see data/README.md)",
                file=sys.stderr,
            )
            return 1
        cfg = TrainConfig(n_games=args.n_games or None, vae_epochs=args.epochs, seed=args.seed)
        train_all(args.data, args.out, cfg)
    else:
        if not os.path.exists(os.path.join(args.models, "config.json")):
            print(f"No model in {args.models}/: run `clash-vae train` first.", file=sys.stderr)
            return 1
        decks = generate_decks(
            load_bundle(args.models),
            n_decks=args.n_decks,
            n_candidates=args.candidates,
            n_opponents=args.opponents,
            seed=args.seed,
        )
        for i, row in decks.iterrows():
            print(
                f"\nDeck {i + 1}  -  predicted win rate {row['predicted win rate']:.1%}  "
                f"(avg elixir {row['avg elixir']:.2f})"
            )
            print("  " + row["cards"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
