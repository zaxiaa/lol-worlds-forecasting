# Synthetic live-feed fixture

`sample-series.jsonl` is a compact, fully synthetic JSONL recording exercising
the offline `ReplayClient` and `LiveTracker` without bundling any recorded
third-party broadcast feed data.

It covers:
- `getLive` and `getEventDetails` payload quirks (absent event `state` and `match.id`)
- Stale initial schedule sides overridden by authoritative window `gameMetadata`
- Real game-start clock reconstruction and catch-up backfill
- Full series progression (`game_starting -> in_game -> finished -> series_finished`)
- Transition to a second series (`0-0 -> 1-0 -> 2-0`)
