param([string]$RunName = "qwen25_3b_sft_v1")
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = "C:\Users\nanhu\miniconda3\envs\rl_env\python.exe"
$ModelManifest = Join-Path $ProjectRoot "models\Qwen2.5-3B-Instruct\download_manifest.json"
if (-not (Test-Path -LiteralPath $ModelManifest)) { throw "Model download is not verified yet." }
$OutputDir = Join-Path $ProjectRoot ("outputs\" + $RunName)
$LaunchFile = Join-Path $OutputDir "launch.json"
if (Test-Path -LiteralPath $LaunchFile) {
    $Previous = Get-Content -LiteralPath $LaunchFile -Raw | ConvertFrom-Json
    $Live = Get-CimInstance Win32_Process -Filter ("ProcessId = " + $Previous.pid) -ErrorAction SilentlyContinue
    if ($Live -and $Live.CommandLine -like "*train_reviewed_sft.py*") {
        $Previous | ConvertTo-Json
        exit 0
    }
    throw "A previous launch exists. Inspect its logs; use an explicit new run name if a restart is necessary."
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "4"
$ScriptPath = Join-Path $PSScriptRoot "train_reviewed_sft.py"
$Arguments = @("-u", ('"' + $ScriptPath + '"'), "--output-dir", ('"' + $OutputDir + '"'))
$Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput (Join-Path $OutputDir "stdout.log") `
    -RedirectStandardError (Join-Path $OutputDir "stderr.log") -WindowStyle Hidden -PassThru
$Launch = @{ pid = $Process.Id; started_at = (Get-Date -Format o); output_dir = $OutputDir;
    script = $ScriptPath; model = "Qwen/Qwen2.5-3B-Instruct"; method = "4-bit QLoRA with TRL" }
$Launch | ConvertTo-Json | Set-Content -LiteralPath $LaunchFile -Encoding UTF8
$Launch | ConvertTo-Json
