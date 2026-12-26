# Scheduled jobs for Worlds 2026 (registered by tools/register_tasks.ps1).
#   -Mode daily   : refresh data/models, score pre-registered predictions, commit reports
#   -Mode prices  : log model vs live market odds for upcoming series, re-forecast, commit
#   -Mode freeze  : frozen pre-knockout forecast (50k sims), commit it
# Commits are local only (never pushed) and limited to predictions/ and reports/,
# so work in progress elsewhere in the repo is never swept into them.
param([ValidateSet("daily", "prices", "freeze")][string]$Mode = "prices")

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
# Task Scheduler may inherit an older environment. Read the persisted, non-secret
# backup-writer settings unless this invocation already supplied an override.
if ($Mode -eq "prices") {
    foreach ($setting in @("LOLWORLDS_STORE", "LOLWORLDS_DATASET")) {
        if (-not [Environment]::GetEnvironmentVariable($setting, "Process")) {
            $saved = [Environment]::GetEnvironmentVariable($setting, "User")
            if ($saved) { [Environment]::SetEnvironmentVariable($setting, $saved, "Process") }
        }
    }
}
$uv = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
if (-not (Test-Path $uv)) { $uv = "uv" }
$logDir = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("scheduled-{0}-{1}.log" -f $Mode, (Get-Date -Format "yyyyMMdd-HHmm"))
$env:PYTHONIOENCODING = "utf-8"

function Run([string[]]$cmd) {
    "`n>>> uv run lolworlds $($cmd -join ' ')  ($(Get-Date -Format s))" | Out-File -Append -Encoding utf8 $log
    & $uv run lolworlds @cmd *>> $log
    "exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
}

function CommitPaths([string]$message) {
    git add -- predictions reports *>> $log
    git diff --cached --quiet -- predictions reports
    if ($LASTEXITCODE -ne 0) {
        git commit -q -m $message -- predictions reports *>> $log
        "committed: $message" | Out-File -Append -Encoding utf8 $log
    }
}

switch ($Mode) {
    "daily" {
        Run @("refresh")
        Run @("prereg-score")
        CommitPaths "Scheduled daily refresh $(Get-Date -Format yyyy-MM-dd): reports and prediction scores"
    }
    "prices" {
        # CLI writers select HFStore from the inherited environment; each log
        # append becomes a dataset commit, with retries against the Space writer.
        # See docs/hosting.md for persistent Task Scheduler environment settings.
        Run @("prereg-log")
        # ChainCC lags a day; forecast picks up newer series scores from the lolesports schedule
        Run @("forecast")
        if ($env:LOLWORLDS_STORE -ne "hf") {
            CommitPaths "Pre-registered predictions and forecast $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
        }
    }
    "freeze" {
        Run @("fetch")
        Run @("forecast", "-n", "50000")
        CommitPaths "Frozen pre-knockout forecast $(Get-Date -Format 'yyyy-MM-dd HH:mm') (scheduled)"
    }
}
