param([string]$Message = ('Update project ' + (Get-Date -Format 'yyyy-MM-dd HH:mm')))
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $ProjectRoot
try {
    git add -A
    if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
    python scripts/check_git_staged.py
    if ($LASTEXITCODE -ne 0) { throw 'Staged-file check failed; nothing was committed or pushed.' }
    git diff --cached --quiet
    if ($LASTEXITCODE -eq 1) {
        git commit -m $Message
        if ($LASTEXITCODE -ne 0) { throw 'git commit failed' }
    } elseif ($LASTEXITCODE -ne 0) { throw 'git diff failed' }
    git push
    if ($LASTEXITCODE -ne 0) { throw 'git push failed; local commits are retained. Resolve remote changes without force-pushing.' }
} finally { Pop-Location }
