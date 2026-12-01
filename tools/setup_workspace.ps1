param(
    [ValidateSet('App','Simulation','All')][string]$Profile = 'App',
    [switch]$InstallPixi,
    [string]$AssetDirectory,
    [switch]$SkipModels,
    [switch]$SkipAssets
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if ($Profile -in @('Simulation','All') -and $repoRoot.Length -gt 70) {
    throw 'For PyTorch on Windows, clone into a shorter path (for example C:\dev\port-sign-partner). This repository path exceeds 70 characters; long header paths can fail to install.'
}
function Invoke-Checked {
    param([string]$Executable,[string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Executable (exit $LASTEXITCODE)" }
}
$pixiCommand = Get-Command pixi -ErrorAction SilentlyContinue
if (-not $pixiCommand -and (Test-Path -LiteralPath "$env:USERPROFILE/.pixi/bin/pixi.exe")) {
    $pixi = "$env:USERPROFILE/.pixi/bin/pixi.exe"
} elseif ($pixiCommand) { $pixi = $pixiCommand.Source }
elseif ($InstallPixi) {
    Invoke-Checked winget @('install','--id','prefix-dev.pixi','--exact','--source','winget','--accept-source-agreements','--accept-package-agreements','--disable-interactivity')
    $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')
    $pixiCommand = Get-Command pixi -ErrorAction SilentlyContinue
    if ($pixiCommand) { $pixi = $pixiCommand.Source }
    elseif (Test-Path -LiteralPath "$env:USERPROFILE/.pixi/bin/pixi.exe") { $pixi = "$env:USERPROFILE/.pixi/bin/pixi.exe" }
    else { throw 'Pixi was installed but not found. Open a new PowerShell and run this script again.' }
} else { throw 'Pixi is missing. Run with -InstallPixi, or install Pixi from https://pixi.sh/ first.' }

Push-Location -LiteralPath $repoRoot
try {
    $appPython = Join-Path $repoRoot 'gesture_lab/.pixi/envs/default/python.exe'
    if ($Profile -in @('App','All')) {
        foreach ($manifest in @('gesture_lab/pixi.toml','humanoid_hackathon_env/pixi.toml')) {
            Invoke-Checked $pixi @('install','--locked','--manifest-path',$manifest)
        }
        if (-not $SkipAssets) {
            $assetArgs = @('tools/fetch_release_assets.py','--bundle','app-assets')
            if ($AssetDirectory) { $assetArgs += @('--offline-dir',$AssetDirectory) }
            Invoke-Checked $appPython $assetArgs
        }
        if (-not $SkipModels) { Invoke-Checked $appPython @('tools/prepare_pose_models.py') }
        Invoke-Checked $appPython @('gesture_lab/preflight.py','--motion-backend','builtin')
    }
    if ($Profile -in @('Simulation','All')) {
        Invoke-Checked $pixi @('install','--locked','--manifest-path','tools/simulation-python/pixi.toml')
        $basePython = Join-Path $repoRoot 'tools/simulation-python/.pixi/envs/default/python.exe'
        $rlPython = Join-Path $repoRoot 'integrations/motion_rl/.venv/Scripts/python.exe'
        if (-not (Test-Path -LiteralPath $rlPython)) {
            Invoke-Checked $basePython @('-m','venv','integrations/motion_rl/.venv')
        }
        Invoke-Checked $rlPython @('-c','import sys; assert sys.version_info[:2] == (3,12), "Simulation requires Python 3.12"')
        Invoke-Checked $rlPython @('-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cpu','--disable-pip-version-check')
        Invoke-Checked $rlPython @('-m','pip','install','-r','integrations/motion_rl/requirements.lock.txt','-r','motion_training/requirements_arms_extra.lock.txt','--disable-pip-version-check')
        if (-not $SkipAssets) {
            $assetArgs=@('tools/fetch_release_assets.py','--bundle','simulation-assets','motion-data','training-results')
            if ($AssetDirectory) { $assetArgs+=@('--offline-dir',$AssetDirectory) }
            Invoke-Checked $rlPython $assetArgs
        }
        Invoke-Checked $rlPython @('-m','pip','check')
        Invoke-Checked $rlPython @('integrations/motion_rl/check_setup.py')
        Invoke-Checked $rlPython @('tools/verify_simulation.py')
    }
    Write-Host 'Setup checks completed. No live robot transport was started.'
} finally { Pop-Location }
