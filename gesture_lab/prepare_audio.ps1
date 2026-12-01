param(
    [string]$PythonPath = (Join-Path $PSScriptRoot '.pixi\envs\default\python.exe'),
    [string]$AudioDir = (Join-Path $PSScriptRoot 'assets\audio')
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $audioDir | Out-Null
$catalogScript = Join-Path $PSScriptRoot 'signal_catalog.py'
$catalogPath = Join-Path $audioDir 'phrases.json'
& $PythonPath $catalogScript --write-audio-catalog $catalogPath --voice haruka
if ($LASTEXITCODE -ne 0) { throw 'Could not export the fixed phrase catalog.' }
$phrases = Get-Content -LiteralPath $catalogPath -Raw -Encoding UTF8 | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $synth.SelectVoice('Microsoft Haruka Desktop')
    $synth.Rate = 1
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($entry in $phrases.PSObject.Properties) {
        $synth.Rate = @{normal=1;slow=0;fast=3}[$entry.Value.speech_rate]
        $filePath = Join-Path $audioDir $entry.Value.file
        $synth.SetOutputToWaveFile($filePath, $format)
        $synth.Speak($entry.Value.text)
        $synth.SetOutputToNull()
    }
} finally { $synth.Dispose() }
& $PythonPath $catalogScript --finalize-audio-dir $audioDir
if ($LASTEXITCODE -ne 0) { throw 'WAV validation or manifest update failed.' }
Write-Output 'Created Haruka persona/rate WAV clips without speaker playback; other voices and legacy clips retained.'
