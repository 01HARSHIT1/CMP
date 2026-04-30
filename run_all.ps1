param(
    [switch]$WithWorker
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"

function Stop-ListeningProcessOnPort {
    param(
        [int]$Port
    )

    $listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique

    foreach ($listenerPid in $listeners) {
        if ($listenerPid -and $listenerPid -ne 0) {
            try {
                Stop-Process -Id $listenerPid -Force -ErrorAction Stop
                Write-Host "Stopped process on port $Port (PID $listenerPid)" -ForegroundColor Yellow
            }
            catch {
                Write-Host "Could not stop PID $listenerPid on port ${Port}: $($_.Exception.Message)" -ForegroundColor DarkYellow
            }
        }
    }
}

function Stop-DuplicateProjectProcesses {
    $matches = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $cmd = $_.CommandLine
        if (-not $cmd) { return $false }
        $isProjectTagged = $cmd -match "AutoMangaPanelCreator"
        $isBackendCmd = $cmd -match "uvicorn app\.main:app --host 127\.0\.0\.1 --port 8000"
        $isWorkerCmd = $cmd -match "training_worker\.py"
        $isFrontendCmd = $cmd -match "next dev" -or $cmd -match "npm run dev"
        return (
            ($isProjectTagged -and ($isBackendCmd -or $isWorkerCmd -or $isFrontendCmd)) -or
            $isBackendCmd -or
            $isWorkerCmd
        )
    }

    foreach ($proc in $matches) {
        try {
            Stop-Process -Id $proc.ProcessId -Force -ErrorAction Stop
            Write-Host "Stopped duplicate process PID $($proc.ProcessId)" -ForegroundColor Yellow
        }
        catch {
            Write-Host "Could not stop duplicate PID $($proc.ProcessId): $($_.Exception.Message)" -ForegroundColor DarkYellow
        }
    }
}

if (-not (Test-Path $BackendDir)) {
    throw "Backend directory not found: $BackendDir"
}
if (-not (Test-Path $FrontendDir)) {
    throw "Frontend directory not found: $FrontendDir"
}
if (-not (Test-Path $VenvPython)) {
    throw "Python venv not found at: $VenvPython`nCreate it first in backend/.venv"
}

# Permanent duplicate-prevention: clean old listeners/processes before start.
Stop-ListeningProcessOnPort -Port 8000
Stop-ListeningProcessOnPort -Port 3000
Stop-ListeningProcessOnPort -Port 3001
Stop-DuplicateProjectProcesses

Write-Host "Starting backend..." -ForegroundColor Cyan
$backendCmd = "& `"$VenvPython`" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -WorkingDirectory $BackendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    $backendCmd
)

Write-Host "Starting frontend..." -ForegroundColor Cyan
$frontendCmd = "npm run dev"
Start-Process powershell -WorkingDirectory $FrontendDir -ArgumentList @(
    "-NoExit",
    "-Command",
    $frontendCmd
)

if ($WithWorker) {
    Write-Host "Starting training worker..." -ForegroundColor Cyan
    $workerCmd = "& `"$VenvPython`" training_worker.py"
    Start-Process powershell -WorkingDirectory $BackendDir -ArgumentList @(
        "-NoExit",
        "-Command",
        $workerCmd
    )
}

Write-Host ""
Write-Host "Launched services in new terminals:" -ForegroundColor Green
Write-Host "- Backend:  http://127.0.0.1:8000/docs"
Write-Host "- Frontend: http://localhost:3000"
if ($WithWorker) {
    Write-Host "- Worker:   RQ training worker started"
}
