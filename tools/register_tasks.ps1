# Registers the Worlds 2026 scheduled tasks for the current user (no admin needed).
# Remove them with:  tools/register_tasks.ps1 -Remove
param([switch]$Remove)

$script = Join-Path $PSScriptRoot "scheduled.ps1"
$names = @("lolworlds-daily", "lolworlds-prices", "lolworlds-freeze")
if ($Remove) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    "removed: $($names -join ', ')"
    return
}

function Action([string]$mode) {
    New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" -Mode $mode"
}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3)
$end = Get-Date "2026-11-17"  # the day after the final

# Daily refresh at 07:30 local through the final.
$daily = New-ScheduledTaskTrigger -Daily -At "07:30"
$daily.EndBoundary = $end.ToString("s")
Register-ScheduledTask -TaskName "lolworlds-daily" -Action (Action "daily") -Trigger $daily -Settings $settings -Force | Out-Null

# Market/model log every 2 hours (each series keeps its last pre-start row).
$prices = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddHours((Get-Date).Hour + 1) `
    -RepetitionInterval (New-TimeSpan -Hours 2) -RepetitionDuration ($end - (Get-Date))
Register-ScheduledTask -TaskName "lolworlds-prices" -Action (Action "prices") -Trigger $prices -Settings $settings -Force | Out-Null

# Frozen pre-knockout forecast: Nov 2, 20:00 local, well before the Nov 3 quarterfinals.
$freeze = New-ScheduledTaskTrigger -Once -At (Get-Date "2026-11-02 20:00")
Register-ScheduledTask -TaskName "lolworlds-freeze" -Action (Action "freeze") -Trigger $freeze -Settings $settings -Force | Out-Null

Get-ScheduledTask -TaskName $names | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
