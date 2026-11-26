param([int]$BatchSize = 96)
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$OutputDir = Join-Path $ProjectRoot 'data\processed\dpo_candidates_local_v1'
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$LaunchFile = Join-Path $OutputDir 'launch.json'
if (Test-Path -LiteralPath $LaunchFile) {
    $Previous = Get-Content -LiteralPath $LaunchFile -Raw | ConvertFrom-Json
    $Live = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $Previous.pid) -ErrorAction SilentlyContinue
    if ($Live -and $Live.CommandLine -like '*generate_local_dpo_candidates.py*') {
        $Previous | ConvertTo-Json
        exit 0
    }
}
$Python = 'C:\Users\nanhu\miniconda3\envs\rl_env\python.exe'
$ScriptPath = Join-Path $PSScriptRoot 'generate_local_dpo_candidates.py'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:OMP_NUM_THREADS = '4'
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Stdout = Join-Path $OutputDir ('stdout_' + $Stamp + '.log')
$Stderr = Join-Path $OutputDir ('stderr_' + $Stamp + '.log')
$Arguments = @('-u', ('"' + $ScriptPath + '"'), '--batch-size', $BatchSize)
$Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $ProjectRoot -WindowStyle Hidden `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
$Launch = @{pid=$Process.Id; started_at=(Get-Date -Format o); script=$ScriptPath; output_dir=$OutputDir; stdout=$Stdout; stderr=$Stderr}
$Launch | ConvertTo-Json | Set-Content -LiteralPath $LaunchFile -Encoding UTF8
$Launch | ConvertTo-Json
