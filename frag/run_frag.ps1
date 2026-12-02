<#
.SYNOPSIS
  One command: set up and run the frag pipeline (Thesis visual GRU on our DIPSER seat crops).

.DESCRIPTION
  From the repository root, in any PowerShell window:

      powershell -ExecutionPolicy Bypass -File frag\run_frag.ps1

  Steps (each is skipped when its result is already there, so a rerun resumes):
    1. find conda and the "fyp-local" environment (created from abi_local.yml if missing)
    2. install what frag needs on top of it: ftfy, regex, pyarrow, tqdm, OpenAI CLIP (no torch change)
    3. check the DIPSER data (runs scripts/downloading/dipser.py if it is missing and .env exists)
    4. run the frag unit tests
    5. crop every annotated student, one frame per second      -> outputs/frag/data/
    6. CLIP ViT-L/14 features of every crop                     -> outputs/frag/data/clip_vitl14_features/
    7. train and evaluate the visual GRU: LOGO and random split, weighted and unweighted loss
                                                                -> outputs/frag/results/, outputs/frag/models/
    8. compare the two loss arms and the train-mean baseline    -> outputs/frag/results/comparison_<split>.csv

  A full log goes to outputs/frag/logs/.

.PARAMETER Quick
  A short trial: one seed, 3 epochs, 100 bootstrap draws. Use it first to check everything runs.
.PARAMETER Split
  logo, random or both (default both).
.PARAMETER Loss
  weighted (the Thesis's bin-weighted MSE), unweighted (plain MSE) or both (default both).
  Both arms are fixed in advance and both are reported by step 8; neither is picked on test results.
.PARAMETER Workers
  Worker processes for cropping and CLIP loading (default 4).
.PARAMETER Force
  Redo the crops and the CLIP features even if they exist.
.PARAMETER SetupOnly
  Stop after the installs and checks (steps 1-4).
.PARAMETER CondaExe
  Path to conda.exe if it is not on PATH.
.PARAMETER EnvName
  Conda environment to use (default fyp-local).
#>
param(
    [switch]$Quick,
    [ValidateSet("logo", "random", "both")][string]$Split = "both",
    [ValidateSet("weighted", "unweighted", "both")][string]$Loss = "both",
    [int]$Workers = 4,
    [switch]$Force,
    [switch]$SetupOnly,
    [string]$CondaExe = "",
    [string]$EnvName = "fyp-local"
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Out = Join-Path $Root "outputs\frag"
New-Item -ItemType Directory -Force (Join-Path $Out "logs") | Out-Null
$Log = Join-Path $Out ("logs\run_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Start-Transcript -Path $Log | Out-Null

function Write-Step([string]$text) { Write-Host ""; Write-Host "=== $text" -ForegroundColor Cyan }
function Stop-Run([string]$text) {
    Write-Host ""
    Write-Host "STOPPED: $text" -ForegroundColor Red
    Write-Host "Log: $Log"
    Stop-Transcript | Out-Null
    exit 1
}
function Invoke-Checked([string]$what, [scriptblock]$block) {
    & $block
    if ($LASTEXITCODE -ne 0) { Stop-Run "$what failed (exit code $LASTEXITCODE)" }
}

# ---------------------------------------------------------------- 1. conda and the environment
Write-Step "1/8 conda environment '$EnvName'"
if (-not $CondaExe) {
    $cmd = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($cmd) { $CondaExe = $cmd.Source }
}
if (-not $CondaExe -and $env:CONDA_EXE) { $CondaExe = $env:CONDA_EXE }
if (-not $CondaExe) {
    $candidates = @(
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe", "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:LOCALAPPDATA\anaconda3\Scripts\conda.exe", "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe",
        "C:\ProgramData\anaconda3\Scripts\conda.exe", "C:\ProgramData\miniconda3\Scripts\conda.exe",
        "C:\anaconda3\Scripts\conda.exe", "D:\anaconda3\Scripts\conda.exe", "D:\Anaconda\Scripts\conda.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { $CondaExe = $c; break } }
}
if (-not $CondaExe -or -not (Test-Path $CondaExe)) {
    Stop-Run "conda not found. Rerun with -CondaExe <path to conda.exe> (Anaconda Prompt: 'where conda')."
}
Write-Host "conda: $CondaExe"

function Get-EnvPython {
    $json = & $CondaExe env list --json | Out-String
    $envs = ($json | ConvertFrom-Json).envs
    foreach ($e in $envs) {
        if ((Split-Path -Leaf $e) -eq $EnvName) {
            $py = Join-Path $e "python.exe"
            if (Test-Path $py) { return $py }
        }
    }
    return $null
}

$Py = Get-EnvPython
if (-not $Py) {
    Write-Host "Environment '$EnvName' not found; creating it from abi_local.yml (takes a while)."
    if ($EnvName -ne "fyp-local") { Stop-Run "abi_local.yml creates 'fyp-local'; create '$EnvName' yourself or drop -EnvName." }
    Invoke-Checked "conda env create" { & $CondaExe env create -f (Join-Path $Root "abi_local.yml") }
    $Py = Get-EnvPython
    if (-not $Py) { Stop-Run "environment '$EnvName' still not found after creating it" }
}
Write-Host "python: $Py"
Invoke-Checked "python check" { & $Py -c "import sys, torch; print('Python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')" }
& $Py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
if ($LASTEXITCODE -eq 3) { Write-Host "WARNING: no CUDA GPU visible to torch; CLIP and training will run on the CPU (slow)." -ForegroundColor Yellow }

# ---------------------------------------------------------------- 2. packages
Write-Step "2/8 packages (ftfy, regex, pyarrow, tqdm, OpenAI CLIP)"
Invoke-Checked "pip install" { & $Py -m pip install --disable-pip-version-check -q ftfy regex pyarrow tqdm }
& $Py -c "import clip" 2>$null
if ($LASTEXITCODE -ne 0) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Stop-Run "git is needed to install CLIP and is not on PATH" }
    Write-Host "Installing OpenAI CLIP (MIT licence, free; --no-deps keeps torch as it is)"
    & $Py -m pip install --disable-pip-version-check -q --no-deps "git+https://github.com/openai/CLIP.git"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Retrying with setuptools<81 and no build isolation (CLIP's setup.py needs pkg_resources)"
        Invoke-Checked "pip install setuptools<81" { & $Py -m pip install --disable-pip-version-check -q "setuptools<81" }
        Invoke-Checked "CLIP install" { & $Py -m pip install --disable-pip-version-check -q --no-deps --no-build-isolation "git+https://github.com/openai/CLIP.git" }
    }
    Invoke-Checked "import clip" { & $Py -c "import clip; print('CLIP models:', clip.available_models())" }
} else {
    Write-Host "CLIP already installed"
}
& $Py -c "import torch; print('torch still', torch.__version__)"

# ---------------------------------------------------------------- 3. data
Write-Step "3/8 DIPSER data"
$Dipser = Join-Path $Root "data\DIPSER"
$zips = @(Get-ChildItem -Path (Join-Path $Dipser "DIPSEER") -Filter "context_cam_*.zip" -Recurse -ErrorAction SilentlyContinue)
if ($zips.Count -eq 0) {
    if (Test-Path (Join-Path $Root ".env")) {
        Write-Host "No camera ZIPs found; downloading DIPSER with scripts/downloading/dipser.py (large)."
        Invoke-Checked "DIPSER download" { & $Py scripts/downloading/dipser.py }
        $zips = @(Get-ChildItem -Path (Join-Path $Dipser "DIPSEER") -Filter "context_cam_*.zip" -Recurse -ErrorAction SilentlyContinue)
    } else {
        Stop-Run "no DIPSER data under data\DIPSER\DIPSEER and no .env with FTP_USER / FTP_PASSWORD to download it (README, Setup > Data)"
    }
}
Write-Host ("camera ZIPs on disk: " + $zips.Count)
if (-not (Test-Path (Join-Path $Dipser "abi_labels"))) { Stop-Run "data\DIPSER\abi_labels is missing (it is in the repository)" }

# ---------------------------------------------------------------- 4. tests
Write-Step "4/8 unit tests"
Invoke-Checked "unit tests" { & $Py -m unittest tests.test_frag }
if ($SetupOnly) {
    Write-Host ""; Write-Host "Setup done (-SetupOnly). Log: $Log" -ForegroundColor Green
    Stop-Transcript | Out-Null
    exit 0
}

# ---------------------------------------------------------------- 5. crops
Write-Step "5/8 seat crops"
$cropArgs = @("-m", "frag.seat_crops", "--num-workers", "$Workers")
if (-not $Force) { $cropArgs += "--skip-existing" }
Invoke-Checked "seat crops" { & $Py @cropArgs }

# ---------------------------------------------------------------- 6. CLIP features
Write-Step "6/8 CLIP ViT-L/14 features"
$featDir = Join-Path $Out "data\clip_vitl14_features"
$featNpy = Join-Path $featDir "ALL_clip_vitl14_frame_features.npy"
$featIdx = Join-Path $featDir "ALL_clip_vitl14_frame_index.parquet"
$featuresCurrent = $false
if ((-not $Force) -and (Test-Path $featNpy) -and (Test-Path $featIdx)) {
    # Current only if the index covers exactly the crops in the dataset.
    & $Py -c "import pandas as pd, sys; d=set(pd.read_parquet('outputs/frag/data/fyp_seat_crops.parquet').image_path); i=set(pd.read_parquet(sys.argv[1]).image_path); sys.exit(0 if d==i else 4)" $featIdx
    if ($LASTEXITCODE -eq 0) { $featuresCurrent = $true }
}
if ($featuresCurrent) {
    Write-Host "features already match the crops; skipping (use -Force to redo)"
} else {
    Write-Host "First run downloads the ViT-L/14 weights once (about 900 MB) into ~/.cache/clip"
    Invoke-Checked "CLIP feature extraction" { & $Py -m frag.clip_features --num-workers $Workers }
}

# ---------------------------------------------------------------- 7. training
Write-Step "7/8 visual GRU"
$trainArgs = @("--quiet")
if ($Quick) { $trainArgs += @("--seeds", "42", "--epochs", "3", "--bootstrap-runs", "100") }
$splits = if ($Split -eq "both") { @("logo", "random") } else { @($Split) }
$losses = if ($Loss -eq "both") { @("weighted", "unweighted") } else { @($Loss) }
foreach ($s in $splits) {
    foreach ($l in $losses) {
        Write-Host ""; Write-Host "--- split: $s, loss: $l"
        Invoke-Checked "training ($s, $l)" { & $Py -m frag.visual_gru --split $s --loss $l @trainArgs }
    }
}

# ---------------------------------------------------------------- 8. comparison
Write-Step "8/8 loss arms vs the train-mean baseline"
$cmpArgs = @("-m", "frag.compare", "--splits") + $splits
if ($Quick) { $cmpArgs += @("--bootstrap-runs", "200") }
Invoke-Checked "comparison" { & $Py @cmpArgs }

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Results: outputs\frag\results\comparison_<split>.csv first, then <split>\ and <split>_unweighted\"
Write-Host "Models:  outputs\frag\models\<split>\ and <split>_unweighted\ (*.pt)"
Write-Host "Log:     $Log"
Stop-Transcript | Out-Null
