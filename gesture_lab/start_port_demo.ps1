param(
    [ValidateSet('Mock','ReadOnly','Trial')][string]$Mode = 'Mock',
    [ValidateSet('Builtin','LearnedArm')][string]$MotionBackend = 'Builtin',
    [ValidateSet('g1_29_arms14','g1_23_arms10')][string]$ArmProfile,
    [string]$Manifest,
    [string]$Labels,
    [string]$SensorConfig,
    [ValidateRange(0,65535)][int]$Port = 8765,
    [ValidateRange(0,65535)][int]$ToolPort = 8767,
    [string]$InterfaceAddress = '192.168.123.99',
    [switch]$EnableLocomotion,
    [switch]$SkipSensorPassword,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
if ($EnableLocomotion -and $Mode -eq 'ReadOnly') {
    throw 'Locomotion cannot be enabled in ReadOnly mode. Use the dedicated Mock or Trial mobile launcher.'
}
if ($EnableLocomotion -and $MotionBackend -ne 'Builtin') {
    throw 'Locomotion is supported only with the Builtin motion backend.'
}
$appPython = Join-Path $PSScriptRoot '.pixi/envs/default/python.exe'
if (-not (Test-Path -LiteralPath $appPython)) { throw 'The prepared application Python is missing.' }
if ($MotionBackend -eq 'LearnedArm' -and $Mode -ne 'Mock' -and [string]::IsNullOrWhiteSpace($ArmProfile)) {
    throw 'Select the actual G1 profile explicitly: -ArmProfile g1_29_arms14 or g1_23_arms10. It is not inferred from telemetry.'
}
if ([string]::IsNullOrWhiteSpace($ArmProfile)) { $ArmProfile = 'g1_29_arms14' }
if ([string]::IsNullOrWhiteSpace($Manifest)) { $Manifest = Join-Path $PSScriptRoot 'config/learned_arm_motions.json' }
if ([string]::IsNullOrWhiteSpace($Labels)) { $Labels = Join-Path $PSScriptRoot 'config/crane_reference_labels.json' }
if ([string]::IsNullOrWhiteSpace($SensorConfig)) { $SensorConfig = Join-Path $PSScriptRoot '../integrations/g1_sensor_ssh/config.example.json' }
if ($MotionBackend -eq 'LearnedArm') { $Manifest = (Resolve-Path -LiteralPath $Manifest).Path }
$Labels = (Resolve-Path -LiteralPath $Labels).Path
$SensorConfig = (Resolve-Path -LiteralPath $SensorConfig).Path
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDirectory = Join-Path $PSScriptRoot ('runs/onsite/' + $runStamp + '-' + $Mode.ToLowerInvariant())
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
$previousSensorPassword = [Environment]::GetEnvironmentVariable('G1_SENSOR_SSH_PASSWORD','Process')
$passwordChanged = $false
Push-Location -LiteralPath $PSScriptRoot
try {
    $backend = $(if ($MotionBackend -eq 'Builtin') {'builtin'} else {'learned_arm'})
    $preflightArgs = @('preflight.py','--motion-backend',$backend,'--profile',$ArmProfile,'--labels',$Labels,
        '--output',(Join-Path $runDirectory 'local_preflight.json'))
    if ($MotionBackend -eq 'LearnedArm') {
        $preflightArgs += @('--manifest',$Manifest)
        if ($Mode -eq 'Mock' -or $Mode -eq 'Trial') { $preflightArgs += '--require-trained' }
        if ($Mode -eq 'Trial') { $preflightArgs += '--onsite-trial' }
    }
    if ($Mode -ne 'Mock') { $preflightArgs += '--require-local-ip' }
    & $appPython @preflightArgs
    if ($LASTEXITCODE -ne 0) { throw 'Local preparation checks failed. No live robot transport was started. See local_preflight.json.' }

    if ($Mode -ne 'Mock' -and -not $SkipSensorPassword -and [string]::IsNullOrEmpty($previousSensorPassword)) {
        $sensorSettings = Get-Content -LiteralPath $SensorConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $sensorSettings.key_file) {
            $secret = Read-Host 'G1 sensor SSH password (hidden; never saved)' -AsSecureString
            $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
            try {
                [Environment]::SetEnvironmentVariable('G1_SENSOR_SSH_PASSWORD',
                    [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer),'Process')
                $passwordChanged = $true
            } finally {
                [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
                $secret.Dispose()
            }
        }
    }
    # A closed browser can leave an old mock server listening. Give a fresh mock
    # session a free OS-selected port instead of stopping an unrelated process.
    if ($Mode -eq 'Mock') {
        $occupiedPorts = @([System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() | ForEach-Object { $_.Port })
        if (-not $PSBoundParameters.ContainsKey('Port') -and $Port -in $occupiedPorts) { $Port = 0 }
        if (-not $PSBoundParameters.ContainsKey('ToolPort') -and $ToolPort -in $occupiedPorts) { $ToolPort = 0 }
    }
    $arguments = @('dimos_desk.py','--mode',$(if ($Mode -eq 'Mock') {'mock'} else {'live'}),
        '--port',$Port,'--mcp-port',$ToolPort,
        '--motion-backend',$backend,
        '--reference-labels',$Labels,'--confirmation-mode','handsign',
        '--sensor-transport','ssh','--sensor-ssh-config',$SensorConfig,'--run-dir',$runDirectory)
    if ($MotionBackend -eq 'LearnedArm') { $arguments += @('--arm-profile',$ArmProfile,'--learned-manifest',$Manifest) }
    if ($Mode -ne 'Mock') { $arguments += @('--interface-address',$InterfaceAddress) }
    if ($Mode -eq 'Trial') { $arguments += '--enable-arm-output' }
    if ($EnableLocomotion) { $arguments += '--enable-locomotion-output' }
    if (-not $NoBrowser) { $arguments += '--open' }
    Write-Host ('Port sign partner: ' + $Mode + ' / ' + $MotionBackend)
    Write-Host 'Camera and surrounding sensors start only from the app buttons.'
    if ($EnableLocomotion) { Write-Host 'G1 locomotion is enabled for explicit text or voice commands only. Camera poses never request walking.' }
    if ($Mode -eq 'ReadOnly') { Write-Host 'Arm output is disabled. Audio and explicitly started sensor reads are available.' }
    & $appPython @arguments
    if ($LASTEXITCODE -ne 0) { throw 'The app ended with an error. Inspect the run directory.' }
} finally {
    if ($passwordChanged) { [Environment]::SetEnvironmentVariable('G1_SENSOR_SSH_PASSWORD',$previousSensorPassword,'Process') }
    $previousSensorPassword = $null
    Pop-Location
}
