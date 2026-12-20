# Source this script before running python/pip commands so all caches and temp files stay on O:\
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot ".cache\pip"
$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:TORCH_HOME = Join-Path $ProjectRoot ".cache\torch"
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TIMM_CACHE_DIR = Join-Path $ProjectRoot ".cache\timm"
$env:MPLCONFIGDIR = Join-Path $ProjectRoot ".cache\matplotlib"
$env:XDG_CACHE_HOME = Join-Path $ProjectRoot ".cache\xdg"
$env:TEMP = Join-Path $ProjectRoot ".tmp"
$env:TMP = Join-Path $ProjectRoot ".tmp"
$env:PYTHONDONTWRITEBYTECODE = "1"
