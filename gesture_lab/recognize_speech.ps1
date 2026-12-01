param([string]$InputPath, [string]$GrammarPath, [switch]$Probe)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$recognizers = @([System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Where-Object { $_.Culture.Name -eq 'ja-JP' })
if ($Probe) {
    @{available=($recognizers.Count -gt 0); engine='windows_speech'; language='ja-JP'; max_seconds=10; local_only=$true} | ConvertTo-Json -Compress
    exit 0
}
if ($recognizers.Count -eq 0) { throw 'Japanese offline speech recognizer is not installed.' }
if (-not $InputPath -or -not (Test-Path -LiteralPath $InputPath -PathType Leaf)) { throw 'A local WAV input is required.' }
$recognizer = [System.Speech.Recognition.SpeechRecognitionEngine]::new($recognizers[0])
try {
    $dictation = [System.Speech.Recognition.DictationGrammar]::new()
    $dictation.Name = 'dictation'
    $recognizer.LoadGrammar($dictation)
    if ($GrammarPath) {
        $phrases = [string[]](Get-Content -LiteralPath $GrammarPath -Raw -Encoding UTF8 | ConvertFrom-Json)
        $choices = [System.Speech.Recognition.Choices]::new($phrases)
        $builder = [System.Speech.Recognition.GrammarBuilder]::new()
        $builder.Culture = $recognizers[0].Culture
        $builder.Append($choices)
        $grammar = [System.Speech.Recognition.Grammar]::new($builder)
        $grammar.Name = 'crane_commands_and_negatives'
        $grammar.Priority = 10
        $recognizer.LoadGrammar($grammar)
    }
    $recognizer.InitialSilenceTimeout = [TimeSpan]::FromSeconds(3)
    $recognizer.BabbleTimeout = [TimeSpan]::FromSeconds(10)
    $recognizer.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(500)
    $recognizer.SetInputToWaveFile((Resolve-Path -LiteralPath $InputPath).Path)
    $parts = [System.Collections.Generic.List[string]]::new()
    $scores = [System.Collections.Generic.List[double]]::new()
    for ($i=0; $i -lt 8; $i++) {
        $result = $recognizer.Recognize([TimeSpan]::FromSeconds(12))
        if ($null -eq $result) { break }
        $parts.Add($result.Text)
        $scores.Add([double]$result.Confidence)
        if ($recognizer.AudioState -eq [System.Speech.Recognition.AudioState]::Stopped) { break }
    }
    $confidence = if ($scores.Count -gt 0) { ($scores | Measure-Object -Minimum).Minimum } else { 0.0 }
    @{text=($parts -join ' '); confidence=$confidence; engine='windows_speech'; language='ja-JP'; local_only=$true} | ConvertTo-Json -Compress
} finally {
    $recognizer.Dispose()
}
