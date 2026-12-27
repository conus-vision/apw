$ErrorActionPreference = 'Stop'
$apwRepo = Split-Path -Parent $PSScriptRoot
$apwArchive = Split-Path -Parent $apwRepo
$apwModel = Join-Path $apwArchive 'models\Llama-3.1-8B-Instruct-Q4_K_M.gguf'
$apwAssets = Join-Path $apwArchive 'research\snapshot\work'
$apwProfiles = Join-Path $apwArchive 'data\profiles'
foreach ($apwRequired in @($apwModel, $apwAssets, $apwProfiles)) {
    if (-not (Test-Path -LiteralPath $apwRequired)) { throw "Missing private APW asset: $apwRequired" }
}
$env:APW_MODEL = $apwModel
$env:APW_ASSET_WORK = $apwAssets
$env:APW_PROFILE_DIR = $apwProfiles
$env:LLAMA_VRAM_QUANTIZER_DLL = Join-Path $apwRepo 'work\quantizer\ggml-base.dll'
Write-Output 'APW local paths configured for this PowerShell session.'
