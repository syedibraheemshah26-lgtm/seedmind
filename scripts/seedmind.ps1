# Update SeedMind from main, rebuild, start the dashboard if needed, and open it.
# Usage: seedmind
# Options: seedmind -Restart   force a restart to load new code
#          seedmind -NoBrowser do not open the browser
#          seedmind -Port 8430  use another port
[CmdletBinding()]
param(
    [int]$Port = 8430,
    [switch]$Restart,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoWsl = (& wsl.exe -e wslpath -a $Root | Out-String).Trim()
if (-not $RepoWsl) { throw "Could not convert $Root to a WSL path." }
Write-Host "SeedMind folder: $Root"

# 1. Pull the latest main branch when possible. A failed pull (offline, local
#    changes) does not stop the local copy from opening.
$before = (& wsl.exe -e bash -lc "cd '$RepoWsl' && git rev-parse HEAD 2>/dev/null" | Out-String).Trim()
& wsl.exe -e bash -lc "cd '$RepoWsl' && git pull --ff-only origin main"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "git pull failed; using the local copy."
}
$after = (& wsl.exe -e bash -lc "cd '$RepoWsl' && git rev-parse HEAD 2>/dev/null" | Out-String).Trim()
$updated = ($before -ne $after)

# 2. Rebuild the engine. Make is incremental, so this is fast when unchanged.
& wsl.exe -e bash -lc "cd '$RepoWsl' && make -j4 SIMD_NATIVE=0"
if ($LASTEXITCODE -ne 0) { throw "Build failed. Fix the build error above." }

function Test-SeedMind([int]$p) {
    try {
        $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$p/api/health")
        $req.Timeout = 1500
        $req.Proxy = $null
        $resp = $req.GetResponse()
        $ok = ([int]$resp.StatusCode -eq 200)
        $resp.Close()
        return $ok
    } catch {
        return $false
    }
}

$running = Test-SeedMind $Port
if ($running -and ($Restart -or $updated)) {
    Write-Host "Restarting SeedMind on port $Port to load the update..."
    # The bracket in [.] keeps pkill from matching this shell command itself.
    & wsl.exe -e bash -lc "pkill -TERM -f 'server/app[.]py --port $Port' >/dev/null 2>&1 || true"
    $gone = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        $alive = (& wsl.exe -e bash -lc "pgrep -f 'server/app[.]py --port $Port' >/dev/null 2>&1 && echo yes || echo no" | Out-String).Trim()
        if ($alive -ne "yes") { $gone = $true; break }
    }
    if (-not $gone) {
        Write-Warning "Old server did not stop in 20 s; ending it."
        & wsl.exe -e bash -lc "pkill -KILL -f 'server/app[.]py --port $Port' >/dev/null 2>&1 || true; sleep 1"
    }
    $running = $false
}

if (-not $running) {
    Write-Host "Starting SeedMind on port $Port..."
    $cmd = "cd '$RepoWsl' && exec python3 -u server/app.py --port $Port >> runtime/seedmind-server.log 2>&1"
    Start-Process -FilePath "wsl.exe" -ArgumentList @("-e", "bash", "-lc", "`"$cmd`"") -WindowStyle Hidden
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-SeedMind $Port) { $ok = $true; break }
    }
    if (-not $ok) {
        Write-Warning "Server did not answer in 30 s. Last log lines:"
        & wsl.exe -e bash -lc "tail -n 20 '$RepoWsl/runtime/seedmind-server.log' 2>/dev/null || true"
        throw "SeedMind did not start on port $Port."
    }
} elseif ($updated) {
    Write-Warning "An update was pulled but the running server did not restart."
} else {
    Write-Host "SeedMind is already running on port $Port. Use 'seedmind -Restart' to restart it."
}

$url = "http://127.0.0.1:$Port"
Write-Host "Opening $url"
if (-not $NoBrowser) { Start-Process $url }
