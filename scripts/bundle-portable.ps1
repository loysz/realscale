<#
.SYNOPSIS
    Builds a self-contained portable Windows distribution in ./dist/RealScale/.
.DESCRIPTION
    1. Copies release binaries (realscale.exe, realscale-cli.exe) and docs/licenses to ./dist/RealScale/.
    2. Downloads realesrgan-ncnn-vulkan (v0.2.0 Windows) into ./dist/RealScale/bin/.
    3. Queries upscayl/custom-models on GitHub to locate and download 3 recommended natural-photo
       NCNN models (4xNomos8kSC, NMKD-Superscale-SP, 4xLSDIRCompactC3) into ./dist/RealScale/models/,
       handling Git LFS pointers transparently and validating every downloaded file.
    4. Mirrors bin/ and models/ to the workspace root so `cargo run` dev runs work immediately.
#>

[CmdletBinding()]
param(
    [string]$NcnnVersion = "v0.2.0"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ReleaseDir = Join-Path $RepoRoot "target\release"
$DistDir = Join-Path $RepoRoot "dist\RealScale"
$DistBinDir = Join-Path $DistDir "bin"
$DistModelsDir = Join-Path $DistDir "models"
$RootBinDir = Join-Path $RepoRoot "bin"
$RootModelsDir = Join-Path $RepoRoot "models"

$GuiExe = Join-Path $ReleaseDir "realscale-gui.exe"
$CliExe = Join-Path $ReleaseDir "realscale-cli.exe"

if (-not (Test-Path $GuiExe) -or -not (Test-Path $CliExe)) {
    Write-Host "Release binaries not found; running cargo build --release --workspace..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        & cargo build --release --workspace
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release --workspace failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistBinDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistModelsDir | Out-Null
New-Item -ItemType Directory -Force -Path $RootBinDir | Out-Null
New-Item -ItemType Directory -Force -Path $RootModelsDir | Out-Null

Write-Host "Copying release binaries and documentation..." -ForegroundColor Cyan
Copy-Item -Path $GuiExe -Destination (Join-Path $DistDir "realscale.exe") -Force
Copy-Item -Path $CliExe -Destination (Join-Path $DistDir "realscale-cli.exe") -Force

foreach ($doc in @("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md")) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $DistDir $doc) -Force
    }
}

function Download-FileChecked {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$OutFile
    )
    $headers = @{ "User-Agent" = "RealScale-Bundler/0.1" }
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -Headers $headers -UseBasicParsing
    if (-not (Test-Path $OutFile) -or (Get-Item $OutFile).Length -eq 0) {
        throw "Downloaded file is missing or empty: $OutFile (from $Url)"
    }
}

function Encode-GitHubPath {
    param([Parameter(Mandatory = $true)][string]$RepoPath)
    $segments = $RepoPath -split '/'
    $encoded = $segments | ForEach-Object { [System.Uri]::EscapeDataString($_) }
    return ($encoded -join '/')
}

function Download-ModelFileWithLfsFallback {
    param(
        [Parameter(Mandatory = $true)][string]$RepoPath,
        [Parameter(Mandatory = $true)][string]$OutFile,
        [Parameter(Mandatory = $true)][bool]$ExpectLargeBinary
    )
    $encoded = Encode-GitHubPath -RepoPath $RepoPath
    $rawUrl = "https://raw.githubusercontent.com/upscayl/custom-models/main/$encoded"
    Download-FileChecked -Url $rawUrl -OutFile $OutFile

    $item = Get-Item $OutFile
    if ($item.Length -lt 1024) {
        $head = Get-Content -Path $OutFile -TotalCount 1 -ErrorAction SilentlyContinue
        if ($head -and $head.StartsWith("version https://git-lfs.github.com")) {
            $mediaUrl = "https://media.githubusercontent.com/media/upscayl/custom-models/main/$encoded"
            Write-Host "  LFS pointer detected; fetching from media.githubusercontent.com..." -ForegroundColor DarkYellow
            Download-FileChecked -Url $mediaUrl -OutFile $OutFile
            $item = Get-Item $OutFile
        }
    }

    if ($ExpectLargeBinary -and $item.Length -lt 102400) {
        throw "Model weights file too small ($($item.Length) bytes): $OutFile"
    }
    if (-not $ExpectLargeBinary) {
        $firstLine = (Get-Content -Path $OutFile -TotalCount 1 -ErrorAction SilentlyContinue)
        if (-not $firstLine -or $firstLine.Trim() -ne "7767517") {
            throw "Invalid NCNN .param header in $OutFile (expected 7767517, got '$firstLine')"
        }
    }
}

# 1. Download and extract realesrgan-ncnn-vulkan into dist/RealScale/bin/
$NcnnExeTarget = Join-Path $DistBinDir "realesrgan-ncnn-vulkan.exe"
$ZipName = "realesrgan-ncnn-vulkan-$NcnnVersion-windows.zip"
$NcnnUrl = "https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases/download/$NcnnVersion/$ZipName"
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("realscale-bundle-" + [System.Guid]::NewGuid().ToString("N"))

try {
    New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    $ZipPath = Join-Path $TempDir $ZipName
    $ExtractDir = Join-Path $TempDir "ncnn"

    Write-Host "Downloading $NcnnUrl ..." -ForegroundColor Cyan
    Download-FileChecked -Url $NcnnUrl -OutFile $ZipPath
    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

    $FoundExe = Get-ChildItem -Path $ExtractDir -Filter "realesrgan-ncnn-vulkan.exe" -Recurse | Select-Object -First 1
    if (-not $FoundExe) {
        throw "realesrgan-ncnn-vulkan.exe not found inside $ZipName"
    }

    $NcnnSourceDir = $FoundExe.DirectoryName
    Copy-Item -Path $FoundExe.FullName -Destination $NcnnExeTarget -Force
    Get-ChildItem -Path $NcnnSourceDir -Filter "*.dll" -File | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $DistBinDir $_.Name) -Force
    }
    Write-Host "Bundled NCNN engine: $NcnnExeTarget" -ForegroundColor Green

    # 2. Query upscayl/custom-models GitHub tree for models/*.param + *.bin pairs
    Write-Host "Querying upscayl/custom-models repository tree..." -ForegroundColor Cyan
    $TreeUrl = "https://api.github.com/repos/upscayl/custom-models/git/trees/main?recursive=1"
    $Headers = @{ "User-Agent" = "RealScale-Bundler/0.1" }
    $TreeResp = Invoke-RestMethod -Uri $TreeUrl -Headers $Headers -UseBasicParsing

    $ModelFiles = $TreeResp.tree | Where-Object { $_.type -eq "blob" -and $_.path -like "models/*" }
    $ParamsByBase = @{}
    $BinsByBase = @{}

    foreach ($entry in $ModelFiles) {
        $p = [string]$entry.path
        if ($p.EndsWith(".param", [System.StringComparison]::OrdinalIgnoreCase)) {
            $base = $p.Substring(0, $p.Length - 6)
            $ParamsByBase[$base] = $p
        }
        elseif ($p.EndsWith(".bin", [System.StringComparison]::OrdinalIgnoreCase)) {
            $base = $p.Substring(0, $p.Length - 4)
            $BinsByBase[$base] = $p
        }
    }

    $AvailablePairs = @()
    foreach ($base in ($ParamsByBase.Keys | Sort-Object)) {
        if ($BinsByBase.ContainsKey($base)) {
            $leaf = [System.IO.Path]::GetFileName($base)
            $AvailablePairs += [PSCustomObject]@{
                Base      = $base
                Leaf      = $leaf
                ParamPath = $ParamsByBase[$base]
                BinPath   = $BinsByBase[$base]
            }
        }
    }

    if ($AvailablePairs.Count -eq 0) {
        throw "No NCNN .param/.bin pairs discovered in upscayl/custom-models/models/"
    }

    $ModelTargets = @(
        @{ Label = "4xNomos8kSC"; Keywords = @("4xnomos8ksc", "nomos8ksc", "nomos8k") },
        @{ Label = "NMKD-Superscale-SP"; Keywords = @("nmkd-superscale-sp", "superscale-sp", "nmkd") },
        @{ Label = "4xLSDIRCompactC3"; Keywords = @("4xlsdircompactc3", "lsdircompactc3", "lsdircompact", "lsdir", "ultramix") }
    )

    $BundledModels = @()
    foreach ($target in $ModelTargets) {
        $matched = $null
        foreach ($kw in $target.Keywords) {
            $matched = $AvailablePairs | Where-Object { $_.Leaf.ToLowerInvariant().Contains($kw) } | Select-Object -First 1
            if ($matched) { break }
        }
        if (-not $matched) {
            throw "Could not match model target '$($target.Label)' in upscayl/custom-models"
        }

        $destParam = Join-Path $DistModelsDir ($matched.Leaf + ".param")
        $destBin = Join-Path $DistModelsDir ($matched.Leaf + ".bin")

        Write-Host "Downloading model '$($matched.Leaf)'..." -ForegroundColor Cyan
        Download-ModelFileWithLfsFallback -RepoPath $matched.ParamPath -OutFile $destParam -ExpectLargeBinary $false
        Download-ModelFileWithLfsFallback -RepoPath $matched.BinPath -OutFile $destBin -ExpectLargeBinary $true
        $BundledModels += $matched.Leaf
    }

    # 3. Mirror bin/ and models/ to workspace root for cargo run dev convenience
    Copy-Item -Path (Join-Path $DistBinDir "*") -Destination $RootBinDir -Recurse -Force
    Copy-Item -Path (Join-Path $DistModelsDir "*") -Destination $RootModelsDir -Recurse -Force

    Write-Host ""
    Write-Host "Portable bundle ready at: $DistDir" -ForegroundColor Green
    Write-Host "  GUI: $DistDir\realscale.exe"
    Write-Host "  CLI: $DistDir\realscale-cli.exe"
    Write-Host "  Models ($($BundledModels.Count)):"
    Get-ChildItem -Path $DistModelsDir -File | Sort-Object Name | ForEach-Object {
        $kb = [math]::Round($_.Length / 1KB, 1)
        Write-Host "    - $($_.Name) ($kb KB)"
    }
}
finally {
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
