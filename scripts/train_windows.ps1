param(
    [Parameter(Mandatory=$true)][string]$Config,
    [string]$CheckpointDir,
    [string]$Resume,
    [switch]$ResearchPilot
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $projectRoot
$python = Join-Path $projectRoot '.venv-cuda\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Create .venv-cuda and install requirements-windows.txt first.' }
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$venvScripts = Join-Path $projectRoot '.venv-cuda\Scripts'
$env:PATH = "$venvScripts;$env:PATH"
$env:HF_HOME = Join-Path $projectRoot 'logs\windows_native_20261204\hf'
$env:TRITON_CACHE_DIR = Join-Path $projectRoot 'logs\windows_native_20261204\triton'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $projectRoot 'logs\windows_native_20261204\inductor'
$env:ARBOR_TORCH_EXTENSIONS_DIR = Join-Path $projectRoot 'logs\windows_native_20261204\extensions'
$env:XDG_CACHE_HOME = Join-Path $projectRoot 'logs\windows_native_20261204\cache'
$env:TORCHINDUCTOR_COMPILE_THREADS = '1'
if ($CheckpointDir) {
    $launchConfigs = Join-Path $projectRoot 'logs\windows_native_20261204\launch_configs'
    New-Item -ItemType Directory -Path $launchConfigs -Force | Out-Null
    $effectiveConfig = Join-Path $launchConfigs (([guid]::NewGuid().ToString('N')) + '.yaml')
    $copyConfig = @'
import sys
from pathlib import Path
import yaml
source = Path(sys.argv[1]).resolve()
cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
cfg["checkpoint"]["dir"] = sys.argv[2]
if cfg.get("entropy_lm_config"):
    cfg["entropy_lm_config"] = str((source.parent / cfg["entropy_lm_config"]).resolve())
with Path(sys.argv[3]).open("x", encoding="utf-8") as stream:
    yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True)
'@
    & $python -c $copyConfig $Config $CheckpointDir $effectiveConfig
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $Config = $effectiveConfig
}
$arguments = if ($ResearchPilot) { @('scripts/run_research_pilot.py', 'run', '--config', $Config) } else { @('-m', 'src.train.train', '--config', $Config) }
if ($Resume) { $arguments += @('--resume', $Resume) }
& $python @arguments
exit $LASTEXITCODE
