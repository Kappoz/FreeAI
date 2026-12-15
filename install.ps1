$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$installRoot = Join-Path $env:LOCALAPPDATA 'Asteria'
$binPath = Join-Path $installRoot 'bin'
$tempRoot = Join-Path $env:TEMP ('asteria-install-' + [guid]::NewGuid().ToString('N'))
$archivePath = Join-Path $tempRoot 'source.zip'

Write-Host 'Downloading Asteria from GitHub...'
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
Invoke-WebRequest 'https://github.com/Kappoz/FreeAI/archive/refs/heads/main.zip' -OutFile $archivePath
Expand-Archive -LiteralPath $archivePath -DestinationPath $tempRoot
$sourceRoot = Join-Path $tempRoot 'FreeAI-main'
if (-not (Test-Path (Join-Path $sourceRoot 'pyproject.toml'))) { throw 'The downloaded Asteria source archive is incomplete.' }
New-Item -ItemType Directory -Path $installRoot -Force | Out-Null
Copy-Item -Path (Join-Path $sourceRoot '*') -Destination $installRoot -Recurse -Force
$localCheckpoint = Join-Path (Get-Location).Path 'data\freeai-model.pt'
if ((Test-Path $localCheckpoint) -and ([IO.Path]::GetFullPath($localCheckpoint) -ne [IO.Path]::GetFullPath((Join-Path $installRoot 'data\freeai-model.pt')))) {
    $installData = Join-Path $installRoot 'data'
    New-Item -ItemType Directory -Path $installData -Force | Out-Null
    Copy-Item -LiteralPath $localCheckpoint -Destination (Join-Path $installData 'freeai-model.pt') -Force
    Write-Host 'Using the trained checkpoint from the current project folder.'
}

if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) { throw 'Install Python 3.12 or newer first, then run this installer again.' }
$python = Join-Path $installRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    & py -3 -m venv (Join-Path $installRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Asteria’s Python environment.' }
}
& $python -m pip install -r (Join-Path $installRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install Asteria’s Python requirements.' }

$torchReady = $false
try { & $python -c 'import torch' *> $null; $torchReady = ($LASTEXITCODE -eq 0) } catch { $torchReady = $false }
if (-not $torchReady) {
    $hasNvidia = [bool](Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)
    if ($hasNvidia) {
        $choice = Read-Host 'Install CUDA-enabled PyTorch for the NVIDIA GPU? (about 2 GB; Y/N)'
        if ($choice -match '^(y|yes)$') {
            & $python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
            if ($LASTEXITCODE -ne 0) {
                Write-Warning 'CUDA PyTorch installation failed; falling back to the CPU version.'
                & $python -m pip install torch
            }
        } else {
            & $python -m pip install torch
        }
    } else {
        & $python -m pip install torch
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not install PyTorch, which Asteria needs to run its model.' }
}
& $python -m pip install -e $installRoot
if ($LASTEXITCODE -ne 0) { throw 'Could not install the Asteria command.' }

New-Item -ItemType Directory -Path $binPath -Force | Out-Null
$commandFile = Join-Path $binPath 'asteria.cmd'
$commandText = "@echo off`r`n`"$installRoot\.venv\Scripts\asteria.exe`" %*`r`n"
Set-Content -LiteralPath $commandFile -Value $commandText -Encoding Default
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$pathEntries = @($userPath -split ';' | Where-Object { $_ })
if (-not ($pathEntries | Where-Object { $_.TrimEnd('\') -ieq $binPath.TrimEnd('\') })) {
    $newUserPath = (@($pathEntries) + $binPath) -join ';'
    [Environment]::SetEnvironmentVariable('Path', $newUserPath, 'User')
}
if (($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ieq $binPath.TrimEnd('\') }).Count -eq 0) {
    $env:Path += ";$binPath"
}

$resolvedTemp = [IO.Path]::GetFullPath($tempRoot)
$resolvedPrefix = [IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\asteria-install-'
if ($resolvedTemp.StartsWith($resolvedPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    Remove-Item -LiteralPath $resolvedTemp -Recurse -Force
}

Write-Host ''
Write-Host 'Asteria is installed. The published model weights will be converted the first time you chat.'
Write-Host 'Start the local engine with: asteria start'
Write-Host 'Chat in the terminal with:  asteria chat'
Write-Host 'Stop it with:               asteria stop'
Write-Host 'Restart PowerShell if the asteria command is not recognized.'
