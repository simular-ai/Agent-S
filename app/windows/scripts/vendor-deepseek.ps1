<#
.SYNOPSIS
Builds the DeepSeek Harness runtime Agent S ships: pinned Node.js plus the packages in
DeepSeekRuntime/package-lock.json, installed without running package scripts.

.DESCRIPTION
The Windows counterpart of app/macos/scripts/vendor-deepseek.sh. The output folder holds
bin/node.exe and node_modules/, pruned to the packages dsh's profile loads, so
ThisPcDeepSeek.Find() accepts it without Node on the PC.

  ./vendor-deepseek.ps1                      build win-x64 (skipped when inputs are unchanged)
  ./vendor-deepseek.ps1 -Runtime win-arm64   build the arm64 runtime
  ./vendor-deepseek.ps1 -Force               rebuild even when the stamp matches
#>
param(
    [ValidateSet('win-x64', 'win-arm64')]
    [string]$Runtime = 'win-x64',
    [string]$Out,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$scripts = $PSScriptRoot
$windows = Split-Path $scripts -Parent
$repo = Split-Path $windows -Parent

$NodeVersion = '24.22.3'
$checksums = @{
    'win-x64'   = 'e612af99f626ab415ea225af6bce5c971feb448cb5cae250bb1c3fa50c5f7d9f'
    'win-arm64' = 'b3cc74a295b39d4f273271e96f58c06dd2b35757ca12abec64c7d0598b434f14'
}

# The version the app accepts at run time lives in one place: HarnessCommand.DeepSeekVersion.
$harness = Join-Path $windows 'AgentS.Core/Harness.cs'
$pinned = [regex]::Match((Get-Content -Raw $harness), 'DeepSeekVersion\s*=\s*"([^"]+)"').Groups[1].Value
if (-not $pinned) { throw "Couldn't read DeepSeekVersion from $harness." }

$manifest = Join-Path $repo 'macos/DeepSeekRuntime'
$packageJson = Join-Path $manifest 'package.json'
$lock = Join-Path $manifest 'package-lock.json'
$declared = (Get-Content -Raw $packageJson | ConvertFrom-Json).dependencies.'@deepseek-ai/dsh'
if ($declared -ne $pinned) {
    throw "package.json pins $declared but HarnessCommand.DeepSeekVersion is $pinned; update one of them."
}

if (-not $Out) { $Out = Join-Path $windows "bin/vendor/$Runtime/DeepSeekRuntime" }
$Out = [IO.Path]::GetFullPath($Out)
$cache = Join-Path $windows 'bin/vendor/cache'
New-Item -ItemType Directory -Force $cache | Out-Null

$stamp = (Get-FileHash -Algorithm SHA256 -LiteralPath $PSCommandPath).Hash.Substring(0, 16) + '-' +
    (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $scripts 'prune-deepseek.ps1')).Hash.Substring(0, 16) + '-' +
    (Get-FileHash -Algorithm SHA256 -LiteralPath $lock).Hash.Substring(0, 16) + '-' + $pinned
$stampFile = Join-Path $Out '.stamp'
if (-not $Force -and (Test-Path $stampFile) -and (Get-Content -Raw $stampFile).Trim() -eq $stamp) {
    Write-Host "Up to date: $Out"
    exit 0
}

$archive = Join-Path $cache "node-v$NodeVersion-$Runtime.zip"
if (-not (Test-Path $archive) -or (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $checksums[$Runtime].ToUpperInvariant()) {
    $url = "https://nodejs.org/dist/v$NodeVersion/node-v$NodeVersion-$Runtime.zip"
    Write-Host "Downloading $url"
    $part = "$archive.part"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash -ne $checksums[$Runtime].ToUpperInvariant()) {
        Remove-Item $part -Force
        throw "The Node.js download doesn't match its pinned checksum."
    }
    Move-Item -Force $part $archive
}

$staging = "$Out.staging"
if (Test-Path $staging) { Remove-Item -Recurse -Force $staging }
New-Item -ItemType Directory -Force $staging | Out-Null
$node = Join-Path $staging 'node'
Expand-Archive -LiteralPath $archive -DestinationPath $node -Force
# The zip nests everything under node-v<version>-<rid>/.
$root = Get-ChildItem $node -Directory | Select-Object -First 1
if (-not $root) { throw "The Node.js archive didn't contain a folder." }
Get-ChildItem $root.FullName | Move-Item -Destination $node
if (Test-Path -LiteralPath $root.FullName) { Remove-Item -LiteralPath $root.FullName -Recurse -Force }

Copy-Item -LiteralPath $packageJson, $lock -Destination $staging
$npm = Join-Path $node 'node_modules/npm/bin/npm-cli.js'
$npmCache = Join-Path $cache 'npm'
& (Join-Path $node 'node.exe') $npm ci --omit=dev --ignore-scripts --no-audit --no-fund --no-update-notifier --loglevel=error --prefix $staging --cache $npmCache
if ($LASTEXITCODE -ne 0) { throw "npm ci failed with exit code $LASTEXITCODE." }

New-Item -ItemType Directory -Force (Join-Path $staging 'bin') | Out-Null
Move-Item -Path (Join-Path $node 'node.exe') -Destination (Join-Path $staging 'bin/node.exe')
Copy-Item -Path (Join-Path $node 'LICENSE') -Destination (Join-Path $staging 'NODE-LICENSE')
Remove-Item -Recurse -Force $node
# Keep only the packages dsh's profile loads, as the macOS vendor script does.
& (Join-Path $scripts 'prune-deepseek.ps1') -Runtime $staging -Packages (Join-Path $manifest 'packages.txt') `
    -Platform ($Runtime -replace '^win-', 'win32-')
# --version does not boot the SDK. Load the native binding from the pruned tree.
Push-Location -LiteralPath $staging
try {
    & (Join-Path $staging "bin/node.exe") -e "require('node-addon-require-builtin').requireBuiltin('fs')"
    if ($LASTEXITCODE -ne 0) { throw "The bundled DeepSeek native binding could not load for $Runtime." }
}
finally { Pop-Location }
Set-Content -Path (Join-Path $staging '.stamp') -Value $stamp -NoNewline

if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force (Split-Path $Out -Parent) | Out-Null
Move-Item -Path $staging -Destination $Out
$size = '{0:N0} MB' -f ((Get-ChildItem -Recurse $Out | Measure-Object -Property Length -Sum).Sum / 1MB)
Write-Host "Built $Out ($size)"
