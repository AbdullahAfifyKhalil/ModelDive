# Build a ModelDive zip for Windows (x86_64), and optionally an MSI with WiX v4.
#
#   pwsh -NoProfile -File packaging\windows\build_zip.ps1 [-Msi] [-Out <dir>]
#
# Needs: Rust stable with the x86_64-pc-windows-msvc target and the MSVC build tools.
# -Msi also needs the WiX v4 CLI (`dotnet tool install --global wix`).
# Optional Authenticode signing: set WINDOWS_SIGN_PFX (path to .pfx) and WINDOWS_SIGN_PASSWORD
# to sign both modeldive.exe (before zipping/MSI) and the final .msi with signtool.exe.
param([switch]$Msi, [string]$Out = "")
$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$Label = $FilePath,
        [switch]$Quiet
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($Quiet) {
            & $FilePath @Arguments | Out-Null
        } else {
            & $FilePath @Arguments
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($code -ne 0) {
        throw "$Label failed with exit code $code"
    }
}

function Find-SignTool {
    $onPath = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    $roots = @()
    if (${env:ProgramFiles(x86)}) { $roots += Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin" }
    if ($env:ProgramFiles) { $roots += Join-Path $env:ProgramFiles "Windows Kits\10\bin" }
    foreach ($root in $roots) {
        if (-not (Test-Path $root)) { continue }
        $found = Get-ChildItem -Path $root -Filter "signtool.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return $null
}

function Invoke-CodeSign {
    param([Parameter(Mandatory = $true)][string]$TargetPath)
    if (-not $env:WINDOWS_SIGN_PFX -or -not $env:WINDOWS_SIGN_PASSWORD) { return }
    if (-not (Test-Path $env:WINDOWS_SIGN_PFX)) {
        throw "WINDOWS_SIGN_PFX is set, but certificate file was not found: $($env:WINDOWS_SIGN_PFX)"
    }
    $signTool = Find-SignTool
    if (-not $signTool) {
        throw "WINDOWS_SIGN_PFX is set, but signtool.exe was not found in PATH or Windows SDK"
    }
    Write-Host "Signing $(Split-Path -Leaf $TargetPath) with Authenticode..."
    Invoke-Native -FilePath $signTool -Arguments @(
        "sign",
        "/f", $env:WINDOWS_SIGN_PFX,
        "/p", $env:WINDOWS_SIGN_PASSWORD,
        "/fd", "SHA256",
        "/tr", "http://timestamp.digicert.com",
        "/td", "SHA256",
        $TargetPath
    ) -Label "signtool ($(Split-Path -Leaf $TargetPath))"
}

$Native = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $Out) { $Out = Join-Path $Native "dist" }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$TargetDir = if ($env:CARGO_TARGET_DIR) {
    if ([System.IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) { $env:CARGO_TARGET_DIR } else { Join-Path (Get-Location).Path $env:CARGO_TARGET_DIR }
} else {
    Join-Path $Native "target"
}
$Version = (Select-String -Path "$Native\Cargo.toml" -Pattern '^version = "(.*)"' | Select-Object -First 1).Matches[0].Groups[1].Value
if (-not $env:MODELDIVE_BUILD) { $env:MODELDIVE_BUILD = (Get-Date).ToUniversalTime().ToString("yyyyMMdd.HHmm") }
Push-Location $Native
try {
    $prevTarget = $env:CARGO_TARGET_DIR
    $env:CARGO_TARGET_DIR = $TargetDir
    Invoke-Native -FilePath "cargo" -Arguments @("build", "--release", "-p", "modeldive-cli", "--target", "x86_64-pc-windows-msvc") -Label "cargo build"
} finally {
    $env:CARGO_TARGET_DIR = $prevTarget
    Pop-Location
}
$Bin = Join-Path $TargetDir "x86_64-pc-windows-msvc\release\modeldive.exe"
if (-not (Test-Path $Bin)) { throw "no binary at $Bin" }
$Stage = Join-Path $Out "ModelDive-$Version-windows-x64"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $Stage | Out-Null
Copy-Item $Bin $Stage
Copy-Item "$Native\..\LICENSE" "$Stage\LICENSE.txt"
Invoke-Native -FilePath "$Stage\modeldive.exe" -Arguments @("--version") -Label "modeldive --version"
$IconTemp = Join-Path $Out "icon-tmp"
Remove-Item -Recurse -Force $IconTemp -ErrorAction SilentlyContinue
Invoke-Native -FilePath "$Stage\modeldive.exe" -Arguments @("icon", $IconTemp) -Label "modeldive icon" -Quiet
if (Test-Path "$IconTemp\ModelDive.ico") {
    Copy-Item "$IconTemp\ModelDive.ico" "$Stage\ModelDive.ico"
}
Remove-Item -Recurse -Force $IconTemp -ErrorAction SilentlyContinue
Invoke-CodeSign -TargetPath "$Stage\modeldive.exe"
Compress-Archive -Force -Path "$Stage\*" -DestinationPath "$Out\ModelDive-$Version-windows-x64.zip"
if ($Msi) {
    $MsiPath = "$Out\ModelDive-$Version-windows-x64.msi"
    Invoke-Native -FilePath "wix" -Arguments @("build", "$PSScriptRoot\modeldive.wxs", "-d", "Version=$Version", "-d", "Stage=$Stage", "-o", $MsiPath) -Label "wix build"
    Invoke-CodeSign -TargetPath $MsiPath
}
