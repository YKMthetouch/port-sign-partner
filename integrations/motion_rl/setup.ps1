$ErrorActionPreference = 'Stop'
$rlDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rlPython = Join-Path $rlDir '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $rlPython)) {
    python -m venv (Join-Path $rlDir '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create isolated virtual environment' }
}
& $rlPython -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw 'CPU Torch installation failed' }
& $rlPython -m pip install -r (Join-Path $rlDir 'requirements.lock.txt') --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw 'RL dependencies installation failed' }
& $rlPython (Join-Path $rlDir 'fetch_model.py')
if ($LASTEXITCODE -ne 0) { throw 'Pinned model download failed' }
& $rlPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency verification failed' }
& $rlPython (Join-Path $rlDir 'check_setup.py')
if ($LASTEXITCODE -ne 0) { throw 'Offline physics setup verification failed' }
