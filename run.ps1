<#
.SYNOPSIS
    One-command local setup, verification, and server launcher for the NidusLab PDF Chatbot.

.DESCRIPTION
    Performs all local setup and verification tasks in order:
      1. Creates the Python virtual environment (.venv) if missing.
      2. Installs/verifies dependencies from requirements.txt.
      3. Checks .env (creates it from .env.example if missing; never prints API keys).
      4. Builds or verifies the PDF extraction & FAISS index (data/processed/chunks.json, data/index/chunks.faiss).
      5. Runs the 33-test pytest suite and offline Recall@4 retrieval benchmark.
      6. Starts the FastAPI server + Web UI via uvicorn.

.EXAMPLE
    .\run.ps1
    .\run.ps1 -Port 8080 -Reload
    .\run.ps1 -Rebuild -Port 8000
    .\run.ps1 -SkipTests -Port 8080
    .\run.ps1 -NoServer
#>

[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [switch]$Rebuild,
    [switch]$RefreshFigures,
    [switch]$SkipTests,
    [switch]$NoServer,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

# 1. Locate Python and create .venv if missing
Write-Step "1/6 Checking Python virtual environment (.venv)"
$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$VenvPytest = Join-Path $PSScriptRoot ".venv\Scripts\pytest.exe"
$VenvUvicorn = Join-Path $PSScriptRoot ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $VenvPython)) {
    $SysPython = Get-Command python -ErrorAction SilentlyContinue
    if (-not $SysPython) {
        $SysPython = Get-Command py -ErrorAction SilentlyContinue
    }
    if (-not $SysPython) {
        throw "Python 3.12+ was not found on PATH. Install Python and re-run .\run.ps1."
    }
    Write-Host "Creating virtual environment in .venv..."
    & $SysPython.Source -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
} else {
    Write-Host "Using existing .venv ($VenvPython)"
}

# 2. Install / verify dependencies (supports both uv-created venvs and standard pip venvs)
Write-Step "2/6 Installing dependencies from requirements.txt"
$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
$HasVenvPip = $false
& $VenvPython -m pip --version *> $null
if ($LASTEXITCODE -eq 0) { $HasVenvPip = $true }

if ($HasVenvPip) {
    & $VenvPython -m pip install --disable-pip-version-check -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
} elseif ($UvCmd) {
    & $UvCmd.Source pip install --python $VenvPython -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "uv pip install failed." }
} else {
    & $VenvPython -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) { throw "ensurepip failed and uv is not installed." }
    & $VenvPython -m pip install --disable-pip-version-check -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}
Write-Host "Dependencies are up to date."

# 3. Verify .env configuration (without printing any secret values)
Write-Step "3/6 Checking environment configuration (.env)"
$EnvFile = Join-Path $PSScriptRoot ".env"
$EnvExample = Join-Path $PSScriptRoot ".env.example"

if (-not (Test-Path $EnvFile)) {
    if (Test-Path $EnvExample) {
        Copy-Item $EnvExample $EnvFile
        Write-Warning "Created .env from .env.example. Open .env and set your GEMINI_API_KEY before calling POST /ask."
    } else {
        Write-Warning ".env not found. Set GEMINI_API_KEY in .env or your shell environment."
    }
} else {
    # Check safely in Python whether a non-placeholder GEMINI_API_KEY is available (never prints key)
    $KeyConfigured = & $VenvPython -c "from app.config import get_settings; k = get_settings().gemini_api_key.strip(); print('yes' if (k and 'your_gemini_api_key' not in k) else 'no')"
    if ($KeyConfigured.Trim() -eq "yes") {
        Write-Host "GEMINI_API_KEY is configured."
    } else {
        Write-Warning "GEMINI_API_KEY looks unset or still uses the placeholder in .env. Live /ask calls require a valid key."
    }
}

# 4. Verify or build the PDF chunks & FAISS index
Write-Step "4/6 Checking PDF index artifacts"
$ChunksPath = Join-Path $PSScriptRoot "data\processed\chunks.json"
$FaissPath = Join-Path $PSScriptRoot "data\index\chunks.faiss"

if ($RefreshFigures) {
    Write-Host "Re-running Gemini Vision figure transcription and rebuilding index..."
    & $VenvPython -m app.ingestion.build_index --refresh-figures
    if ($LASTEXITCODE -ne 0) { throw "Index rebuild with --refresh-figures failed." }
} elseif ($Rebuild -or -not (Test-Path $ChunksPath) -or -not (Test-Path $FaissPath)) {
    Write-Host "Building chunks.json and FAISS index from Machine_Learning_Essentials.pdf..."
    & $VenvPython -m app.ingestion.build_index
    if ($LASTEXITCODE -ne 0) { throw "Index build failed." }
} else {
    Write-Host "Pre-built index found (data/processed/chunks.json & data/index/chunks.faiss). Pass -Rebuild to regenerate."
}

# 5. Run unit/integration tests and offline retrieval Recall@4 verification
if (-not $SkipTests) {
    Write-Step "5/6 Running automated tests (pytest) and offline Recall@4 check"
    & $VenvPytest -v
    if ($LASTEXITCODE -ne 0) { throw "pytest suite failed." }

    & $VenvPython -m scripts.evaluate --mode retrieval --top-k 4
    if ($LASTEXITCODE -ne 0) { throw "Offline retrieval recall check failed." }
} else {
    Write-Step "5/6 Skipping tests (-SkipTests set)"
}

if ($NoServer) {
    Write-Host ""
    Write-Host "All setup and verification steps completed (-NoServer set)." -ForegroundColor Green
    exit 0
}

# 6. Check port availability and launch FastAPI server
Write-Step "6/6 Starting FastAPI server on http://${BindHost}:${Port}"
$PortInUse = & $VenvPython -c "import socket, sys; s = socket.socket(); s.settimeout(0.5); res = s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); print('busy' if res == 0 else 'free')" $Port
if ($PortInUse.Trim() -eq "busy") {
    Write-Warning "Port $Port is already in use (for example by a running Docker container or another uvicorn process)."
    Write-Host "Stop the existing service (e.g., 'docker compose down') or re-run with: .\run.ps1 -Port 8080" -ForegroundColor Yellow
    exit 1
}

Write-Host "  Web UI      : http://${BindHost}:${Port}/" -ForegroundColor Green
Write-Host "  POST /ask   : http://${BindHost}:${Port}/ask" -ForegroundColor Green
Write-Host "  Health      : http://${BindHost}:${Port}/health" -ForegroundColor Green
Write-Host "  OpenAPI Docs: http://${BindHost}:${Port}/docs" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server."
Write-Host ""

$UvicornArgs = @("app.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) {
    $UvicornArgs += "--reload"
}
& $VenvUvicorn @UvicornArgs
