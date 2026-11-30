param(
    [Parameter(Mandatory)][string]$Setup,
    [Parameter(Mandatory)][string]$EvidenceDirectory,
    [string]$UpgradeSetup,
    [switch]$Development,
    [switch]$RequireSigned
)

$ErrorActionPreference = 'Stop'
$profile = if ($Development) { 'Agent S Dev' } else { 'Agent S' }
$install = Join-Path $env:RUNNER_TEMP "agent-s-install-$([Guid]::NewGuid())"
$executable = Join-Path $install 'current/AgentS.Windows.exe'
$data = Join-Path $env:LOCALAPPDATA "Simular/$profile"
$marker = Join-Path $data "installer-smoke-$([Guid]::NewGuid()).txt"

function Install([string]$path) {
    $setupProcess = Start-Process -FilePath $path -ArgumentList @('--silent', '--installto', "`"$install`"") -Wait -PassThru
    if ($setupProcess.ExitCode -ne 0 -or !(Test-Path -LiteralPath $executable)) {
        throw "Installer did not produce a runnable executable (exit $($setupProcess.ExitCode))."
    }
}

New-Item -Path $data -ItemType Directory -Force | Out-Null
Set-Content -LiteralPath $marker -Value 'Existing Agent S user data'
try {
    Install $Setup
    if ($UpgradeSetup) {
        $before = Get-Content -LiteralPath (Join-Path $install 'current/sq.version') -Raw
        Install $UpgradeSetup
        $after = Get-Content -LiteralPath (Join-Path $install 'current/sq.version') -Raw
        if ($before -eq $after -or $after -notmatch '<version>0\.0\.2</version>') {
            throw 'The second installer did not upgrade the installed version.'
        }
    }
    if ((Get-Content -LiteralPath $marker -Raw).Trim() -ne 'Existing Agent S user data') {
        throw 'Installer changed the existing user data directory.'
    }
    if ($RequireSigned) {
        foreach ($file in @($executable, (Join-Path $install 'Update.exe'))) {
            $signature = Get-AuthenticodeSignature -LiteralPath $file
            if ($signature.Status -ne 'Valid' -or !$signature.TimeStamperCertificate -or
                $signature.SignerCertificate.Subject -notmatch '(?:^|,\s*)O="Simular, Inc\."(?:,|$)') {
                throw "Invalid or unexpected installed signature: $file"
            }
        }
    }
    & powershell.exe -NoProfile -STA -File (Join-Path $PSScriptRoot 'smoke.ps1') `
        -Executable $executable -EvidenceDirectory $EvidenceDirectory
    if ($LASTEXITCODE -ne 0) { throw 'The installed app failed its startup smoke test.' }
}
finally { Remove-Item -LiteralPath $marker -Force }


# ---- ARM64 Helper & Package Payload Verification ----
Write-Host "Starting ARM64 helper and package payload verification..."
rustup target add aarch64-pc-windows-msvc
if ($LASTEXITCODE -ne 0) { throw "Failed to add aarch64-pc-windows-msvc Rust target." }

$projectRoot = Split-Path -Parent $PSScriptRoot
$windowsProj = Join-Path $projectRoot 'AgentS.Windows/AgentS.Windows.csproj'
$packageScript = Join-Path $PSScriptRoot 'package-installer.ps1'

$armPublish = Join-Path $env:RUNNER_TEMP 'agent-s-arm64-publish'
if (Test-Path $armPublish) { Remove-Item -LiteralPath $armPublish -Recurse -Force }

Write-Host "Publishing AgentS.Windows for win-arm64..."
dotnet publish $windowsProj -c Release -p:Platform=ARM64 -r win-arm64 -o $armPublish
if ($LASTEXITCODE -ne 0) { throw "ARM64 dotnet publish failed ($LASTEXITCODE)." }

$armCore = Join-Path $armPublish 'agents-core.exe'
if (-not (Test-Path -LiteralPath $armCore)) { throw "agents-core.exe missing from ARM64 publish output." }

$bytes = [System.IO.File]::ReadAllBytes($armCore)
$peOffset = [System.BitConverter]::ToInt32($bytes, 0x3C)
$machine = [System.BitConverter]::ToUInt16($bytes, $peOffset + 4)
Write-Host "Published ARM64 helper PE machine type: 0x$($machine.ToString('X4'))"
if ($machine -ne 0xAA64) { throw "Expected published helper PE machine type 0xAA64 (ARM64), got 0x$($machine.ToString('X4'))" }

$armPkgOut = Join-Path $env:RUNNER_TEMP 'agent-s-arm64-pkg'
if (Test-Path $armPkgOut) { Remove-Item -LiteralPath $armPkgOut -Recurse -Force }

Write-Host "Packaging ARM64 installer..."
& $packageScript -PublishDirectory $armPublish -OutputDirectory $armPkgOut -Version 0.0.1 -Runtime win-arm64 -Development
if ($LASTEXITCODE -ne 0) { throw "package-installer.ps1 for ARM64 failed ($LASTEXITCODE)." }

$nupkg = Get-ChildItem -LiteralPath $armPkgOut -Filter '*-full.nupkg' | Select-Object -First 1
if (-not $nupkg) { throw "ARM64 full.nupkg not found in $armPkgOut" }
Write-Host "Verifying payload in $($nupkg.FullName)..."

$zip = [System.IO.Compression.ZipFile]::OpenRead($nupkg.FullName)
try {
    $entry = $zip.Entries | Where-Object { $_.FullName -like '*agents-core.exe' } | Select-Object -First 1
    if (-not $entry) { throw "agents-core.exe missing from ARM64 package payload." }

    $extracted = Join-Path $armPkgOut 'extracted-agents-core.exe'
    $entryStream = $entry.Open()
    $fileStream = [System.IO.File]::Create($extracted)
    try {
        $entryStream.CopyTo($fileStream)
    }
    finally {
        $fileStream.Dispose()
        $entryStream.Dispose()
    }

    $extBytes = [System.IO.File]::ReadAllBytes($extracted)
    $extPeOffset = [System.BitConverter]::ToInt32($extBytes, 0x3C)
    $extMachine = [System.BitConverter]::ToUInt16($extBytes, $extPeOffset + 4)
    Write-Host "Packaged ARM64 helper PE machine type: 0x$($extMachine.ToString('X4'))"
    if ($extMachine -ne 0xAA64) { throw "Expected packaged helper PE machine type 0xAA64 (ARM64), got 0x$($extMachine.ToString('X4'))" }
    Write-Host "PASS: ARM64 helper PE architecture is 0xAA64 in both published output and installer package."
}
finally {
    $zip.Dispose()
}
