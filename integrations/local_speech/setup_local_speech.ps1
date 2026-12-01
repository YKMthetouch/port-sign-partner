param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$SpeechWorkspace = (Resolve-Path -LiteralPath $PSScriptRoot).Path
if (-not $PythonPath) {
    $PythonPath = Join-Path $SpeechWorkspace '..\..\gesture_lab\.pixi\envs\default\python.exe'
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw 'Python 3.11 is required.' }
$SpeechVenv = Join-Path $SpeechWorkspace '.venv'
& $PythonPath -m venv $SpeechVenv
if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated speech environment.' }
$SpeechPython = Join-Path $SpeechVenv 'Scripts\python.exe'
& $SpeechPython -m pip install --disable-pip-version-check -r (Join-Path $SpeechWorkspace 'requirements.lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install locked speech dependencies.' }
& $SpeechPython (Join-Path $SpeechWorkspace 'prepare_asr.py')
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the pinned local speech model.' }
Write-Output 'Local CPU speech recognition is prepared. No microphone was opened.'
