# Build an unsigned ModelDive zip for Windows (x86_64), and optionally an MSI with WiX v4.
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_zip.ps1 [-Msi]
#
# Needs: Rust stable with the x86_64-pc-windows-msvc target and the MSVC build tools.
# -Msi also needs the WiX v4 CLI (`dotnet tool install --global wix`).
# Not signed: SmartScreen warns on first run. To sign: signtool sign /fd SHA256 /tr <timestamp-url> /td SHA256 modeldive.exe
# NOT RUN by the packaging pass on macOS (recipe only).
param([switch]$Msi, [string]$Out = "")
$ErrorActionPreference = "Stop"
$Native = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $Out) { $Out = Join-Path $Native "dist" }
New-Item -ItemType Directory -Force $Out | Out-Null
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
    cargo build --release -p modeldive-cli --target x86_64-pc-windows-msvc
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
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
Copy-Item "$Native\THIRD_PARTY_NOTICES.md" $Stage
Copy-Item "$Native\..\LICENSE" "$Stage\LICENSE.txt"
& "$Stage\modeldive.exe" --version
if ($LASTEXITCODE -ne 0) { throw "modeldive --version failed with exit code $LASTEXITCODE" }
$IconTemp = Join-Path $Out "icon-tmp"
Remove-Item -Recurse -Force $IconTemp -ErrorAction SilentlyContinue
& "$Stage\modeldive.exe" icon $IconTemp | Out-Null
if (Test-Path "$IconTemp\ModelDive.ico") {
    Copy-Item "$IconTemp\ModelDive.ico" "$Stage\ModelDive.ico"
}
Remove-Item -Recurse -Force $IconTemp -ErrorAction SilentlyContinue
Compress-Archive -Force -Path "$Stage\*" -DestinationPath "$Out\ModelDive-$Version-windows-x64.zip"
if ($Msi) {
    wix build "$PSScriptRoot\modeldive.wxs" -d Version=$Version -d Stage=$Stage -o "$Out\ModelDive-$Version-windows-x64.msi"
    if ($LASTEXITCODE -ne 0) { throw "wix build failed with exit code $LASTEXITCODE" }
}
