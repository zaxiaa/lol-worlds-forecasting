---
title: Worlds 2026 Playground
emoji: 🌍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
short_description: Worlds forecasts, draft tools and live model probabilities
---

# Worlds 2026 Playground

An unofficial League of Legends Worlds forecasting and draft application.
Runs on CPU Basic (2 vCPU, 16 GB RAM), with durable state in a private dataset.
See `docs/hosting.md` for setup, background jobs, and the optional PC backup writer.

## Attribution and licences

- [ChainCC](https://chaincc.lol): open match data, **CC BY 4.0**.
- [GPTilt](https://huggingface.co/datasets/gptilt/lol-esports-matches) /
  [Leaguepedia](https://lol.fandom.com): esports data, **CC BY-SA 3.0**.
- The unofficial lolesports feed supplies current schedules, scores and live information.
- Market prices come from the Polymarket and Kalshi public APIs.
- This application is not affiliated with or endorsed by Riot Games.

Source-specific licences continue to apply to data and derived artifacts.
Raw frames and bookmaker odds are excluded from deployment. Not betting advice.
