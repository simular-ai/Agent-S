param(
    [Parameter(Mandatory)][string]$Package
)

$ErrorActionPreference = 'Stop'
$testProject = Join-Path $PSScriptRoot '../AgentS.Core.Tests'
dotnet build $testProject -c Release
if ($LASTEXITCODE -ne 0) { throw 'Could not build the catalog verifier.' }
$verifier = Join-Path $testProject 'bin/Release/net10.0/AgentS.Core.Tests.dll'
$signTool = @(Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" -File |
    Sort-Object { [version]$_.Directory.Parent.Name } -Descending)[0].FullName
if (-not $signTool) { throw 'Windows SDK SignTool is required.' }

$staging = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "agent-s-catalog-$([guid]::NewGuid())")
$certificates = @()
try {
    $payload = New-Item -ItemType Directory -Path (Join-Path $staging.FullName 'payload')
    $stagedPackage = Join-Path $payload.FullName (Split-Path -Leaf $Package)
    Copy-Item -LiteralPath $Package -Destination $stagedPackage
    Write-Host 'Creating the unsigned catalog fixture.'
    $unsigned = Join-Path $staging.FullName 'unsigned.cat'
    New-FileCatalog -Path $payload.FullName -CatalogFilePath $unsigned -CatalogVersion 2.0 | Out-Null

    function New-TestCatalog([string]$Name) {
        Write-Host "Creating the $Name signing certificate."
        $certificate = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=Agent S catalog CI $Name" `
            -CertStoreLocation 'Cert:\CurrentUser\My' -NotAfter (Get-Date).AddHours(2)
        $script:certificates += $certificate.Thumbprint
        $publicKey = Join-Path $staging.FullName "$Name.cer"
        Export-Certificate -Cert $certificate -FilePath $publicKey | Out-Null
        # The ephemeral Windows runner can use machine trust without the
        # interactive root import confirmation in the current-user store.
        Write-Host "Trusting the $Name test certificate."
        foreach ($store in 'Root', 'TrustedPublisher') {
            & certutil.exe -f -addstore $store $publicKey | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "Could not trust the $Name test certificate in $store." }
        }
        $catalog = Join-Path $staging.FullName "$Name.cat"
        Copy-Item -LiteralPath $unsigned -Destination $catalog
        Write-Host "Signing the $Name catalog."
        & $signTool sign /fd SHA256 /s My /sha1 $certificate.Thumbprint $catalog | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Could not sign the $Name test catalog." }
        $signature = Get-AuthenticodeSignature -LiteralPath $catalog
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $certificate.Thumbprint) {
            throw "The $Name fixture must have a valid signature from its own trusted certificate."
        }
        return $certificate.Thumbprint
    }

    function Assert-Result([string]$Label, [int]$Expected, [string]$Catalog, [string]$Candidate, [string]$Signer) {
        $arguments = @($verifier, 'verify-update-catalog', $Candidate, $Catalog)
        if ($Signer) { $arguments += $Signer }
        & dotnet @arguments
        if ($LASTEXITCODE -ne $Expected) {
            throw "$Label expected exit code $Expected but got $LASTEXITCODE."
        }
        Write-Host "PASS: $Label"
    }

    $trusted = New-TestCatalog 'trusted'
    $null = New-TestCatalog 'other'
    $signed = Join-Path $staging.FullName 'trusted.cat'
    Assert-Result 'Accept the matching package and trusted signer' 0 $signed $stagedPackage $trusted

    # Match the module resolution order inherited by .NET when launched from pwsh.
    $modulePath = $env:PSModulePath
    $pwshModules = Join-Path (Split-Path -Parent (Get-Command pwsh -ErrorAction Stop).Source) 'Modules'
    try {
        $env:PSModulePath = "$pwshModules;$modulePath"
        Assert-Result 'Accept the signed package with PowerShell 7 modules first in PSModulePath' 0 $signed $stagedPackage $trusted
    }
    finally {
        $env:PSModulePath = $modulePath
    }

    Assert-Result 'Reject a test signer under the production policy' 2 $signed $stagedPackage
    Assert-Result 'Reject the unsigned catalog' 2 $unsigned $stagedPackage $trusted
    Assert-Result 'Reject the other trusted signer' 2 (Join-Path $staging.FullName 'other.cat') $stagedPackage $trusted

    $extraFile = Join-Path $payload.FullName 'unexpected.bin'
    Set-Content -LiteralPath $extraFile -Value 'unexpected'
    Assert-Result 'Reject an extra payload file' 2 $signed $stagedPackage $trusted
    Remove-Item -LiteralPath $extraFile

    $renamed = Join-Path $payload.FullName 'AgentS-999.0.0-full.nupkg'
    Move-Item -LiteralPath $stagedPackage -Destination $renamed
    Assert-Result 'Reject a renamed package' 2 $signed $renamed $trusted
    Move-Item -LiteralPath $renamed -Destination $stagedPackage

    Add-Content -LiteralPath $stagedPackage -Value 'tampered'
    Assert-Result 'Reject a tampered package' 2 $signed $stagedPackage $trusted
}
finally {
    foreach ($thumbprint in $certificates) {
        foreach ($store in 'Cert:\LocalMachine\Root', 'Cert:\LocalMachine\TrustedPublisher', 'Cert:\CurrentUser\My') {
            $certificatePath = Join-Path $store $thumbprint
            if (Test-Path -LiteralPath $certificatePath) { Remove-Item -LiteralPath $certificatePath }
        }
    }
    Remove-Item -LiteralPath $staging.FullName -Recurse -Force
}
