<#
.SYNOPSIS
    Downloads the official realesrgan-ncnn-vulkan Windows release into ./bin/ and prepares ./models/.
.DESCRIPTION
    Fetches xinntao/Real-ESRGAN-ncnn-vulkan v0.2.0 for Windows x64, extracts
    realesrgan-ncnn-vulkan.exe and vcomp140.dll into ./bin/, and creates ./models/
    so you can drop in community NCNN (.param/.bin) or ONNX models.
#>

[CmdletBinding()]
param(
    [string]$Version = "v0.2.0",
    [switch]$IncludeBundledModels
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$BinDir = Join-Path $RepoRoot "bin"
$ModelsDir = Join-Path $RepoRoot "models"

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$ZipName = "realesrgan-ncnn-vulkan-$Version-windows.zip"
$DownloadUrl = "https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases/download/$Version/$ZipName"
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("realscale-ncnn-" + [System.Guid]::NewGuid().ToString("N"))
$ZipPath = Join-Path $TempDir $ZipName
$ExtractDir = Join-Path $TempDir "extracted"

try {
    New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    Write-Host "Downloading $DownloadUrl ..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $DownloadUrl -OutFile $ZipPath -UseBasicParsing

    Write-Host "Extracting archive..." -ForegroundColor Cyan
    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

    $ExeItem = Get-ChildItem -Path $ExtractDir -Filter "realesrgan-ncnn-vulkan.exe" -Recurse | Select-Object -First 1
    if (-not $ExeItem) {
        throw "Could not find realesrgan-ncnn-vulkan.exe inside the downloaded archive."
    }

    $SourceRoot = $ExeItem.DirectoryName
    Copy-Item -Path $ExeItem.FullName -Destination (Join-Path $BinDir "realesrgan-ncnn-vulkan.exe") -Force

    $DllItem = Join-Path $SourceRoot "vcomp140.dll"
    if (Test-Path $DllItem) {
        Copy-Item -Path $DllItem -Destination (Join-Path $BinDir "vcomp140.dll") -Force
    }

    if ($IncludeBundledModels) {
        $BundledModels = Join-Path $SourceRoot "models"
        if (Test-Path $BundledModels) {
            Copy-Item -Path (Join-Path $BundledModels "*") -Destination $ModelsDir -Recurse -Force
            Write-Host "Copied bundled default models into $ModelsDir" -ForegroundColor Green
        }
    }

    $FinalExe = Join-Path $BinDir "realesrgan-ncnn-vulkan.exe"
    if (-not (Test-Path $FinalExe)) {
        throw "Verification failed: $FinalExe was not created."
    }

    Write-Host ""
    Write-Host "Setup complete!" -ForegroundColor Green
    Write-Host "  Binary: $FinalExe"
    Write-Host "  Models: $ModelsDir"
    Write-Host ""
    Write-Host "Recommended natural photography NCNN models (.param + .bin -> place in ./models/):" -ForegroundColor Yellow
    Write-Host "  - 4xNomos8kSC"
    Write-Host "  - 4x_NMKD-Superscale-SP_178000_G"
    Write-Host "  - 4xLSDIRCompactC3"
    Write-Host "Browse OpenModelDB: https://openmodeldb.info/"
}
finally {
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
