param([string]$CatalogPath, [string]$AudioDir)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $AudioDir | Out-Null
$catalog = Get-Content -LiteralPath $CatalogPath -Raw -Encoding UTF8 | ConvertFrom-Json
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $synth.SelectVoice('Microsoft Haruka Desktop')
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($entry in $catalog.PSObject.Properties) {
        if ($entry.Value.voice -ne 'haruka') { continue }
        $synth.Rate = @{normal=1;slow=0;fast=3}[$entry.Value.speech_rate]
        $synth.SetOutputToWaveFile((Join-Path $AudioDir $entry.Value.file),$format)
        $synth.Speak($entry.Value.text)
        $synth.SetOutputToNull()
    }
} finally { $synth.Dispose() }
Write-Output 'Generated fixed Haruka command announcements without audio playback.'
