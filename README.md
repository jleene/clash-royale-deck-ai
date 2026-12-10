# Clash Royale Deck AI

An AI that generates Clash Royale decks.

I trained a variational autoencoder (VAE) on about 1.1 million ranked games so that it learns what a real deck
looks like. Sampling from it gives new decks that look realistic. A second model, which predicts who wins a
matchup, then keeps the best of them. A third model, trained on different games, scores the result so the
decks are not graded by the model that picked them.

## What I found

- About 11% of the dataset was corrupted (decks with the same card twice), so I removed it.
- The deck itself says little about who wins. Card levels matter more, so every comparison is made at equal
  levels.
- Decks sampled at random from the VAE are realistic but average. Filtering them with the matchup model gives
  decks that the referee model rates 59.5%, against 57.8% for the 30 most played real decks.
- Searching directly in the VAE's latent space for the best deck did not work: it always collapsed onto the
  same deck.

These scores are estimates from models, not results from playing the decks. The full experiment is in
[`notebooks/deck_generator.ipynb`](notebooks/deck_generator.ipynb), and pre-trained models are in `models/`.
