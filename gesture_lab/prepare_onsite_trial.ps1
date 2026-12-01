param(
    [Parameter(Mandatory=$true)][ValidateSet('g1_29_arms14','g1_23_arms10')][string]$ArmProfile,
    [Parameter(Mandatory=$true)][string]$Labels,
    [string]$Manifest,
    [string]$InterfaceAddress = '192.168.123.99',
    [string]$SensorConfig,
    [string]$PhysicsModel
)
$ErrorActionPreference='Stop'
if ([string]::IsNullOrWhiteSpace($Manifest)) {
    $Manifest = Join-Path $PSScriptRoot 'config/learned_arm_motions.json'
}
function Format-TrialArgument {
    param([string]$Value)
    return "'" + $Value.Replace("'", "''") + "'"
}
function Format-TrialStartCommand {
    param([string]$Launcher, [string]$Profile, [string]$ManifestPath,
          [string]$LabelsPath, [string]$Address, [string]$Sensors)
    $parts = @('powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', (Format-TrialArgument $Launcher), '-Mode', 'Trial',
        '-ArmProfile', (Format-TrialArgument $Profile),
        '-Manifest', (Format-TrialArgument $ManifestPath),
        '-Labels', (Format-TrialArgument $LabelsPath),
        '-InterfaceAddress', (Format-TrialArgument $Address))
    if (-not [string]::IsNullOrWhiteSpace($Sensors)) {
        $parts += @('-SensorConfig', (Format-TrialArgument $Sensors))
    }
    return $parts -join ' '
}
function Assert-TrialMachineModel {
    param($MachineType, [string]$Profile, [string]$PhysicsModelPath)
    if (($MachineType -isnot [int]) -and ($MachineType -isnot [long])) {
        throw 'Measured Machine Type must be an integer from the read-only snapshot.'
    }
    if ($MachineType -notin @(1,2,3,4,5)) {
        throw ('No reviewed trial model is available for Machine Type '+$MachineType+'. Do not reuse a legacy or revision-1 model.')
    }
    $expectedProfile=if ($MachineType -in @(1,4)) {'g1_23_arms10'} else {'g1_29_arms14'}
    if ($Profile -ne $expectedProfile) { throw 'Measured Machine Type contradicts the explicitly selected arm profile.' }
    if ($MachineType -in @(1,2,3)) {
        if (-not [string]::IsNullOrWhiteSpace($PhysicsModelPath)) {
            throw 'Revision-1 model overrides are only available for measured Machine Type 4 or 5.'
        }
        return
    }
    if ([string]::IsNullOrWhiteSpace($PhysicsModelPath)) {
        throw 'Machine Type 4/5 requires an explicitly selected revision-1 PhysicsModel.'
    }
    $modelData=Get-Content -LiteralPath $PhysicsModelPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $modelTypes=@($modelData.applicable_mode_machine)
    if ($modelData.model_revision -ne 'official_rev_1_0' -or $modelData.model_builder -ne 'rev1_model' -or
        $modelData.profile -ne $Profile -or $modelTypes.Count -ne 1 -or
        (($modelTypes[0] -isnot [int]) -and ($modelTypes[0] -isnot [long])) -or $modelTypes[0] -ne $MachineType -or
        $modelData.hand_model -ne 'official_unitree_rubber_hand_convex' -or
        ($modelData.rubber_hand_collision_enabled -isnot [bool]) -or $modelData.rubber_hand_collision_enabled -ne $true -or
        ($modelData.hardware_geometry_verified -isnot [bool]) -or $modelData.hardware_geometry_verified -ne $false) {
        throw 'The selected revision-1 model does not match the measured Machine Type and official rubber-hand scope.'
    }
}
$appPython=Join-Path $PSScriptRoot '.pixi/envs/default/python.exe'
$sdkPython=Join-Path $PSScriptRoot '../humanoid_hackathon_env/.pixi/envs/default/python.exe'
$rlPython=Join-Path $PSScriptRoot '../integrations/motion_rl/.venv/Scripts/python.exe'
$alignmentScript=Join-Path $PSScriptRoot '../motion_training/onsite_alignment.py'
foreach ($executable in @($appPython,$sdkPython,$rlPython)) {
    if (-not (Test-Path -LiteralPath $executable)) { throw ('Prepared Python is missing: '+$executable) }
}
$Labels=(Resolve-Path -LiteralPath $Labels).Path
$Manifest=(Resolve-Path -LiteralPath $Manifest).Path
if (-not [string]::IsNullOrWhiteSpace($PhysicsModel)) {
    $PhysicsModel=(Resolve-Path -LiteralPath $PhysicsModel).Path
}
if (-not [string]::IsNullOrWhiteSpace($SensorConfig)) {
    $SensorConfig=(Resolve-Path -LiteralPath $SensorConfig).Path
}
$labelData=Get-Content -LiteralPath $Labels -Raw -Encoding UTF8 | ConvertFrom-Json
if ($labelData.labels_confirmed -ne $true) {
    throw 'Review the source-to-sign mapping before preparation. The labels file must record that completed review; this script never confirms labels for you.'
}
$stamp=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$runDirectory=Join-Path $PSScriptRoot ('runs/onsite/'+$stamp+'-prepare')
$alignmentDirectory=Join-Path $runDirectory 'alignment'
$trialDirectory=Join-Path $runDirectory 'trial'
$snapshot=Join-Path $runDirectory 'measured_rest.json'
New-Item -ItemType Directory -Path $runDirectory | Out-Null
Push-Location -LiteralPath $PSScriptRoot
try {
    & $appPython preflight.py --manifest $Manifest --profile $ArmProfile --labels $Labels --require-trained --require-local-ip --output (Join-Path $runDirectory 'preflight.json')
    if ($LASTEXITCODE -ne 0) { throw 'Local checks failed. No robot transport started.' }
    Write-Host 'Reading stationary G1 telemetry only. No arm publisher is created.'
    & $sdkPython capture_arm_rest.py --profile $ArmProfile --interface-address $InterfaceAddress --output $snapshot
    if ($LASTEXITCODE -ne 0) { throw 'Read-only rest capture failed. No trajectory was sent.' }
    $restSnapshot=Get-Content -LiteralPath $snapshot -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $restSnapshot.samples -or @($restSnapshot.samples).Count -lt 10) {
        throw 'Read-only rest snapshot has insufficient observations. No trial package will be selected.'
    }
    Assert-TrialMachineModel -MachineType ($restSnapshot.samples[-1].mode_machine) -Profile $ArmProfile -PhysicsModelPath $PhysicsModel
    Write-Host 'Checking measured-rest connections and handoff hypotheses in local MuJoCo.'
    $alignmentArgs=@($alignmentScript,'--manifest',$Manifest,'--labels',$Labels,'--profile',$ArmProfile,
        '--snapshot',$snapshot,'--all','--output',$alignmentDirectory)
    if (-not [string]::IsNullOrWhiteSpace($PhysicsModel)) { $alignmentArgs+=@('--physics-model',$PhysicsModel) }
    & $rlPython @alignmentArgs
    if ($LASTEXITCODE -ne 0) { throw 'Measured-rest physics checks failed. No trial package was selected.' }
    & $appPython trial_package.py --candidate (Join-Path $alignmentDirectory 'aligned_library_candidate.json') --suite (Join-Path $alignmentDirectory 'alignment_suite.json') --base-manifest $Manifest --snapshot $snapshot --labels $Labels --profile $ArmProfile --output $trialDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Trial evidence checks failed. See the alignment reports; no trial package was selected.' }
    Write-Host ('Prepared trial files: '+$trialDirectory)
    Write-Host 'No arm motion was sent. The trial is not a report of hardware safety or completion.'
    Write-Host 'First, with staff observing and the app closed, the short acquisition/release probe is:'
    $probeParts=@('&',(Format-TrialArgument $appPython),
        (Format-TrialArgument (Join-Path $PSScriptRoot 'probe_arm_handoff.py')),
        '--mode','live','--enable-arm-output','--profile',(Format-TrialArgument $ArmProfile),
        '--manifest',(Format-TrialArgument (Join-Path $trialDirectory 'library.json')),
        '--labels',(Format-TrialArgument (Join-Path $trialDirectory 'labels.json')),
        '--interface-address',(Format-TrialArgument $InterfaceAddress),
        '--output',(Format-TrialArgument (Join-Path $runDirectory 'handoff-probe')))
    Write-Host ($probeParts -join ' ')
    Write-Host 'The probe may make a small rest correction. It cancels before learned motion; observe arms and torso through release.'
    Write-Host 'Start the app separately for a supervised trial with:'
    Write-Host (Format-TrialStartCommand -Launcher (Join-Path $PSScriptRoot 'start_port_demo.ps1') `
        -Profile $ArmProfile -ManifestPath (Join-Path $trialDirectory 'library.json') `
        -LabelsPath (Join-Path $trialDirectory 'labels.json') -Address $InterfaceAddress -Sensors $SensorConfig)
} finally { Pop-Location }
