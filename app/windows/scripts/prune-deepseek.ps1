param(
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Packages,
    [ValidateSet('win32-x64', 'win32-arm64')][string]$Platform = 'win32-x64'
)
# Windows port of app/macos/DeepSeekRuntime/tools/prune.py: keep the packages Agent S's profile
# loads, then drop sources, declarations, maps, docs and other platforms' prebuilt binaries.
$ErrorActionPreference = 'Stop'
$keep = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($line in Get-Content $Packages) {
    $entry = $line.Trim()
    if ($entry -and -not $entry.StartsWith('#')) { [void]$keep.Add($entry) }
}

# The shared allowlist records the macOS variants. Keep the corresponding native Windows packages.
foreach ($package in "node-addon-require-builtin-$Platform-msvc", "@koromix/koffi-$Platform", "@img/sharp-$Platform") {
    [void]$keep.Add($package)
}

function Prune-Modules([string]$modules, [string]$prefix) {
    if (-not (Test-Path -LiteralPath $modules)) { return }
    foreach ($entry in Get-ChildItem -LiteralPath $modules -Directory) {
        $names = if ($entry.Name.StartsWith('@')) { @(Get-ChildItem -LiteralPath $entry.FullName -Directory | ForEach-Object { $entry.Name + '/' + $_.Name }) }
                 else { @($entry.Name) }
        foreach ($name in $names) {
            $rel = if ($prefix) { "$prefix/node_modules/$name" } else { $name }
            $path = Join-Path $modules $name
            if (-not $keep.Contains($rel)) { Remove-Item -LiteralPath $path -Recurse -Force }
            else { Prune-Modules (Join-Path $path 'node_modules') $rel }
        }
        if ($entry.Name.StartsWith('@') -and -not (Get-ChildItem -LiteralPath $entry.FullName -Force)) {
            Remove-Item -LiteralPath $entry.FullName -Force
        }
    }
}

$nodeModules = Join-Path $Runtime 'node_modules'
Write-Host 'Removing packages the profile does not load...'
Prune-Modules $nodeModules ''

Write-Host 'Stripping sources, maps and other platforms...'
foreach ($pattern in '*.map', '*.md', '*.d.ts', '*.d.mts', '*.d.cts', '*.tsbuildinfo') {
    Get-ChildItem -LiteralPath $nodeModules -Recurse -File -Filter $pattern -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch '^(license|licence|notice)' } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}
$dropDirs = 'docs', 'test', 'tests', '__tests__', 'example', 'examples', 'src'
foreach ($dir in Get-ChildItem -LiteralPath $nodeModules -Recurse -Directory -ErrorAction SilentlyContinue) {
    if ($dropDirs -notcontains $dir.Name) { continue }
    if ($dir.Name -eq 'src') {
        $hasJs = Get-ChildItem -LiteralPath $dir.FullName -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Extension -in '.js', '.mjs', '.cjs' } | Select-Object -First 1
        if ($hasJs) { continue }
    }
    Remove-Item -LiteralPath $dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
}
foreach ($prebuilds in Get-ChildItem -LiteralPath $nodeModules -Recurse -Directory -Filter 'prebuilds' -ErrorAction SilentlyContinue) {
    foreach ($platformDir in Get-ChildItem -LiteralPath $prebuilds.FullName -Directory) {
        if ($platformDir.Name -ne $Platform) { Remove-Item -LiteralPath $platformDir.FullName -Recurse -Force }
    }
}
$sum = (Get-ChildItem -Recurse -File $Runtime -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
Write-Host ('Pruned to {0:N0} MB' -f ($sum / 1MB))
