# Slidev decks

One Slidev deck per project:

- `complex_mnist/` — Week 3 (Hyperparameter Hippies)
- `image_caption/` — Week 4
- `reddit_summariser/` — Week 6 (Bayesian Buccaneers)

Install dependencies once from this directory:

```sh
pnpm install
```

Run or build a deck:

```sh
pnpm dev:complex_mnist
pnpm build:complex_mnist

pnpm dev:image_caption
pnpm build:image_caption

pnpm dev:reddit_summariser
pnpm build:reddit_summariser
```

Each deck still has its own `slides.md` and deploy config (`netlify.toml` / `vercel.json`) because deployment points at the individual deck directory.
