Param(
    [switch]$Run
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Write-Host "==> Capybara Fruit Run • setup (Windows)"

# Pick a Python launcher
$py = Get-Command py -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue

if ($py) {
    $venvCmd = "py -3 -m venv .venv"
} elseif ($python) {
    $venvCmd = "python -m venv .venv"
} else {
    Write-Error "Python not found. Install Python 3 and retry."
}

if (-not (Test-Path .venv)) {
    Write-Host "==> Creating virtual environment: .venv"
    iex $venvCmd
} else {
    Write-Host "==> Using existing virtual environment: .venv"
}

$venvPy = Join-Path .venv 'Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
    Write-Error ".venv looks broken (missing python). Remove .venv and rerun."
}

Write-Host "==> Upgrading pip"
& $venvPy -m pip install --upgrade pip

Write-Host "==> Installing dependencies"
& $venvPy -m pip install -r requirements.txt

if ($Run) {
    Write-Host "==> Launching game"
    & $venvPy main.py
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host ""
Write-Host "Activate the venv and run:" -NoNewline; Write-Host "  .\.venv\Scripts\Activate.ps1; python main.py" -ForegroundColor Yellow
Write-Host "Or run directly without activating:" -NoNewline; Write-Host "  .\.venv\Scripts\python.exe main.py" -ForegroundColor Yellow
Write-Host ""
Write-Host "Tip: run with -Run to install and start immediately." -ForegroundColor DarkGray

