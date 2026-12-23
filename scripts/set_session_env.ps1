<#
.SYNOPSIS
    Applies process-scoped TrustRAG cache environment variables pointing to D:\TrustRAG_cache.
.DESCRIPTION
    Does NOT modify permanent Windows user or system environment variables.
    Dot-source this script in PowerShell before running pip, Python, or Ollama:
        . .\scripts\set_session_env.ps1
#>

param(
    [string]$CacheRoot = "D:\TrustRAG_cache"
)

$env:TRUSTRAG_CACHE_ROOT = $CacheRoot
$env:HF_HOME             = Join-Path $CacheRoot "huggingface"
$env:OLLAMA_MODELS       = Join-Path $CacheRoot "ollama_models"
$env:PIP_CACHE_DIR       = Join-Path $CacheRoot "pip"
$env:TMP                 = Join-Path $CacheRoot "tmp"
$env:TEMP                = Join-Path $CacheRoot "tmp"
$env:TRUSTRAG_DEVICE     = "cpu"

$dirs = @($env:HF_HOME, $env:OLLAMA_MODELS, $env:PIP_CACHE_DIR, $env:TMP)
foreach ($d in $dirs) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}

Write-Host "TrustRAG session-scoped cache environment active (no permanent OS edits):"
Write-Host "  HF_HOME       = $env:HF_HOME"
Write-Host "  OLLAMA_MODELS = $env:OLLAMA_MODELS"
Write-Host "  PIP_CACHE_DIR = $env:PIP_CACHE_DIR"
Write-Host "  TMP / TEMP    = $env:TMP"
Write-Host "  TRUSTRAG_DEVICE = $env:TRUSTRAG_DEVICE"
