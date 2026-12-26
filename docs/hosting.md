# Hosting on a private Hugging Face Space

The app runs `streamlit_app.py` in a **private Docker Space** on **CPU Basic**:
2 vCPU, 16 GB RAM, free hardware. There is no paid hardware or persistent disk
in this setup. A separate **private dataset repo** holds durable state:

- `predictions/worlds2026.csv`: append-only prediction evidence, one dataset
  commit per append, with optimistic concurrency protection for multiple writers;
- `reports/`: forecasts (CSV and Markdown), scores, and serving model metadata;
- `models/lolworlds-models-<snapshot>.tar.gz`: trained model bundles;
- `logs/scheduler.jsonl`: the most recent 1,000 scheduler events.

The Space's disk is disposable. At boot it fetches public ChainCC/GPTilt match
data, installs the newest dataset model bundle, and restores reports and prediction
history. Successful remote report/log writes also update local copies for the UI.
Raw match data, frames, bookmaker odds, and local keys are excluded from uploads.
Tests and their recorded feed fixtures are also omitted from the Space code upload.

## One-time setup

1. Create a Hugging Face account at <https://huggingface.co/join>.
2. In **Settings → Access Tokens**, create a write token that can create/manage
   your private Space and dataset, write their contents, and set Space secrets.
   Save only the token in `.hf_token` in the project root using a text editor.
   This file is gitignored. `HF_TOKEN` can override it for automation.
3. Keep your trained models in `data/models/` and current reports in `reports/`.
   The deployment script builds the models bundle locally; no raw data is bundled.
   The existing frozen `reports/models/` artifacts are also needed by the in-game
   model. Include intended code changes in git's index (`git add` or a normal
   commit in your own workflow); only tracked files are uploaded as code.
4. Preview the deployment from the repo root:

   ```powershell
   uv run python tools/deploy_hf.py
   ```

   The default is a **dry run**. It prints repository IDs, each upload path and
   size, and secret/variable names. It never displays token values or writes to
   the Hub. The username defaults to authenticated `whoami()`; use
   `--username YOUR_USERNAME` to avoid even that lookup and plan fully offline.
   Without a token or username, the preview uses an explicit `<username>` placeholder.

5. Review the preview, then deploy:

   ```powershell
   uv run python tools/deploy_hf.py --yes
   ```

   Defaults are `YOUR_USERNAME/lolworlds` (Space) and
   `YOUR_USERNAME/lolworlds-data` (dataset). Override with `--username`,
   `--space-name`, and `--dataset-name`. The script creates both private repos
   with `exist_ok`, selects `cpu-basic`, sets the secret **HF_TOKEN** and variables
   **LOLWORLDS_STORE=hf** and **LOLWORLDS_DATASET**, seeds the dataset, and uploads
   code. It prints the Space URL. Existing repos are made private before uploading.

The Space card comes from `deploy/space/README.md`, replacing the root README
only in the uploaded Space. Hugging Face no longer offers a Streamlit Space type,
so this is a **Docker Space**: `deploy/space/Dockerfile` (uploaded as `Dockerfile`)
builds Python **3.12**, installs `requirements.txt` (Linux platform markers; the
app is installed from `.`) and runs `streamlit_app.py` on port 7860.

## Updating

```powershell
# Preview, then upload tracked code only; dataset and secrets are untouched.
uv run python tools/deploy_hf.py --update-code
uv run python tools/deploy_hf.py --update-code --yes

# Preview, then rebuild/upload models plus reports/models serving artifacts.
uv run python tools/deploy_hf.py --update-models
uv run python tools/deploy_hf.py --update-models --yes
```

A full deployment can also be rerun. It never replaces prediction history:
initial history is imported in a commit, a longer local prefix can extend it,
and an already-ahead dataset is retained. Divergent histories stop deployment
instead of discarding rows. Historical imported timestamps predate their initial
dataset commit; later scheduled appends have individual commit timestamps as
evidence. Do not rewrite/rebase dataset history or manually edit the prediction log.

Restart the Space after a manual model update to install the newest bundle and
restore the latest serving metadata. Code changes trigger a Space rebuild.

After dependency changes, regenerate requirements with the project's usual uv
export workflow and update `sdk_version` in the Space card to the installed
Streamlit version. Windows-only dependencies must have platform markers; do not
add an unconditional `pywin32` pin.

## Background jobs and cold starts

Only `streamlit_app.py` starts the scheduler, and only with HF storage selected.
A process-wide guard prevents duplicate schedulers across sessions and reruns.
The background thread warms the forecast preparation/simulation and draft-engine
caches shared with the pages. Jobs run in separate low-priority subprocesses,
with numerical worker pools limited to one thread to leave CPU for the UI:

- **Every 30 minutes**, append pre-registrations only if an unstarted Worlds
  series starts strictly in the future and within the next eight days. The
  prediction writer separately checks each market's conservative pre-start cutoff.
- **Every two hours**, re-forecast using the latest feed results and save CSV/MD
  to the dataset.
- **Around 07:30 UTC daily**, fetch public data, run `draft-train --deploy` and
  `ingame-train --deploy`, rebuild and upload the bundle and changed reports.
  A dataset bundle for the same snapshot skips retraining. A boot after 07:30
  catches up once. Training can take 15–20 minutes on this hardware.

The existing in-game refit requires historical per-minute frames, which are not
part of this deployment. When frames are absent, the daily job logs an explicit
skipped in-game step, retains the last serving in-game model, and refreshes draft
models. A PC with frames can run the existing refit and upload via
`--update-models --yes`. No training, rating, or evaluation protocol is changed.

Every job records starts, completion/skips, failures and duration in the bounded
scheduler log. The prediction log is never capped. Failed jobs can retry at
their next scheduled run, and distinct jobs can run while a daily refit continues.

The free Space **sleeps after about 48 hours without visitors**. Background jobs
do not keep it awake, and no jobs run while it sleeps. Waking/rebuilding may incur
a public-data bootstrap wait; the forecast/draft caches then warm in the background.
Dataset commits survive sleep/restarts, but unuploaded local work does not.

## Optional PC backup writer

The existing Windows `tools/scheduled.ps1 -Mode prices` uses the same storage
selection through the CLI. For a one-off run from the repo root:

```powershell
$env:LOLWORLDS_STORE = "hf"
$env:LOLWORLDS_DATASET = "YOUR_USERNAME/lolworlds-data"
# Keep the write token in the gitignored .hf_token file; do not paste it in logs.
& ./tools/scheduled.ps1 -Mode prices
```

For the registered task, persist the two non-secret settings in the Windows user
environment (the prices script reads them when no process-level override exists):

```powershell
[Environment]::SetEnvironmentVariable("LOLWORLDS_STORE", "hf", "User")
[Environment]::SetEnvironmentVariable("LOLWORLDS_DATASET", "YOUR_USERNAME/lolworlds-data", "User")
```

The task must run as the user with access to this repo and `.hf_token`. The PC
can append while the Space sleeps, or concurrently while it is awake; compare-and-swap
retries preserve both writers' rows. In HF prices mode the script does not make
local prediction/report git commits. Clear these environment settings to restore
the original local-only behavior. With no storage environment variables, all CLI
commands continue to use today's local repo paths.

## Sources and licences

ChainCC is **CC BY 4.0**; GPTilt/Leaguepedia is **CC BY-SA 3.0**. Current schedules,
scores and live data use the unofficial lolesports feed. Market prices use the
Polymarket and Kalshi public APIs. Source-specific licences apply to their data
and derived artifacts. The app is not affiliated with Riot Games. Not betting advice.
