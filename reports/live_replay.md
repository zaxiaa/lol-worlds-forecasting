# Live feed replay — 2026-10-31

`ReplayClient` implements the `LiveClient` interface entirely from JSONL.
Requests use the latest identical URL/params response at or before its simulated
`clock`. Aligned window misses may use an available neighbor within 10 seconds
(earlier wins a tie); otherwise they are empty. Recorded errors raise
`FeedError`. Required metadata misses also fail explicitly. Future responses
are never used.

`replay_session(path, step_s=10)` runs the actual `LiveTracker`, `FramePipeline`,
local serving model and ratings context. It returns dictionaries with the
requested names, match label, game number, status, error, minute, probability
and blue/red series score, plus timestamps and diagnostic fields. Polling
starts at the next 10-second boundary to allow the initial discovery/details
request pair to arrive; the final recorded timestamp is included.

The 40,071,866-byte source recording became a **400,201-byte fixture: 288 of
3,785 requests**. The builder traces replay requests, removes duplicate polls,
and keeps window endpoint frames and only the fields serving consumes. It
verifies exact equality of all **1,462 timeline steps** before accepting the
compact fixture. Regeneration instructions and the source hash are in
`tests/fixtures/feed/README.md`.

The observed timeline (UTC, displayed scores in named team order):

| First replay poll | Match/game | State | Score |
|---|---|---|---|
| Oct 31 20:50:40 | LYON–LOS, game 3 | game_starting | 1–1 |
| 21:03:00 | LYON–LOS, game 3 | in_game | 1–1 |
| 21:39:10 | LYON–LOS, game 3 | finished | 1–1, official score pending |
| 21:43:40 | LYON–LOS, game 3 | series_finished | 2–1 |
| 21:54:10 | Hanwha–Bilibili, game 1 | game_starting | 0–0 |
| 22:49:40 | Hanwha–Bilibili, game 2 | game_starting | 0–1 |
| 23:43:50 | Hanwha–Bilibili, game 2 | series_finished | 0–2 |
| Nov 1 00:54:03 | Hanwha–Bilibili | final state retained | 0–2 |

The independent game-start oracle scans the recording's earliest nonempty
window: **21:01:19.159Z**. LYON's displayed clock reaches 36.8 minutes and
stays within **9.14 seconds** of latest-frame time minus that start. Across
212 distinct predicted frames, blue probability spans **30.7%–87.7%**, with
gold differences from −2,057 to +4,286. Predictions remain finite, strictly
inside (0, 1), and are higher on average with a substantial gold lead. Every
normal timeline step has no feed error and identifies the available match.

Three additional tracker bugs were fixed, each with a replay test:

- An empty latest window during play returned to champion select. It now
  retains the last known game state.
- Correcting sides after champion select left the prior assigned to the old
  blue team. The tracker now updates the prior and any existing predictions.
- Details omit event state, and `getLive` can still say `inProgress` after a
  clinching score. A completed game with that official score now ends the series.

Each regression was temporarily reintroduced independently, with `live.py`
restored byte for byte after every run. All listed tests failed as expected:

| Temporary revert | Failing replay test(s) |
|---|---|
| Replace nested event merge with a shallow merge | `test_replay_identifies_every_in_progress_match` |
| Ignore window orientation; trust schedule sides | `test_replay_window_sides_override_stale_recorded_schedule` |
| Initialize history from event start instead of probing game start | `test_replay_minute_clock_uses_real_game_start`; `test_replay_backfill_includes_first_recorded_window` |
| Ignore clinching scores | `test_replay_progression_and_series_scores` |
| Keep the old prior when sides change | `test_replay_updates_rating_prior_when_sides_are_corrected` |
| Treat any empty window as champion select | `test_replay_never_returns_to_champion_select_mid_game` |

The clock revert exceeded the 1.5-minute tolerance by 21:18:10 (error 1.69
minutes). The orientation test delays an earlier **recorded** metadata response
while advancing recorded windows: in the unmodified session the schedule fixes
its sides before frames arrive, so ordinary replay alone cannot detect removal
of the orientation fix. No payload values or window timestamps are invented.

Coverage limitation: the only supplied recording has windows for LYON–LOS
**game 3 only**, and no observed interval with a non-clinching completed game
and no active next game. HLE–BLG covers metadata, next-game selection, score
updates and series completion; it cannot verify gameplay clocks or odds.
An additional recording is needed for a genuine within-series
`between_games` → next-game gameplay replay. Missing unrecorded windows remain
empty instead of being synthesized.

Validation is offline, with no packages installed or model/training code
changed. The full requested command,
`.venv/Scripts/python -m pytest -q tests -p no:cacheprovider`, passed:
**392 passed, 1 skipped in 122.32 s**. The replay module alone passed
**17 tests in 6.99 s**. The existing whole suite exceeds the 10-second target independently of
these tests. No git commit was made.
