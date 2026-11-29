using System.Diagnostics;
using System.Text;

namespace AgentS.Windows;

internal static class UpdateCatalog
{
    internal static async Task Verify(string package, string catalog, CancellationToken cancelToken
#if UPDATE_CATALOG_TEST
        , string? testSigner = null
#endif
        )
    {
        var payload = Path.GetDirectoryName(Path.GetFullPath(package))!;
        if (!File.Exists(package) || Directory.EnumerateFileSystemEntries(payload).Take(2).Count() != 1)
            throw new InvalidDataException("Expected only the update package in the catalog payload.");

        var powerShellDirectory = Path.Combine(Environment.SystemDirectory, "WindowsPowerShell", "v1.0");
        var powerShell = new ProcessStartInfo(Path.Combine(powerShellDirectory, "powershell.exe"))
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
        };
        foreach (var arg in new[] { "-NoProfile", "-NonInteractive", "-EncodedCommand" })
            powerShell.ArgumentList.Add(arg);
        // A .NET child can inherit PowerShell 7's module path. Use the modules shipped with Windows PowerShell.
        powerShell.Environment["PSModulePath"] = Path.Combine(powerShellDirectory, "Modules");
        powerShell.Environment["AGENT_S_UPDATE_CATALOG"] = catalog;
        powerShell.Environment["AGENT_S_UPDATE_PAYLOAD"] = payload;
#if UPDATE_CATALOG_TEST
        if (testSigner is not null) powerShell.Environment["AGENT_S_CATALOG_TEST_SIGNER"] = testSigner;
#endif
        var signerCheck = """
            if (!$signature.TimeStamperCertificate) { throw 'The update catalog signature has no timestamp certificate.' }
            if ($signature.SignerCertificate.Subject -notmatch '(?:^|,\s*)O="Simular, Inc\."(?:,|$)') {
                throw 'The update catalog signer is not Simular, Inc.'
            }
            """;
#if UPDATE_CATALOG_TEST
        if (testSigner is not null)
            signerCheck = """
                if ($signature.SignerCertificate.Thumbprint -cne $env:AGENT_S_CATALOG_TEST_SIGNER) {
                    throw 'The update catalog signer does not match the test certificate.'
                }
                """;
#endif
        var command = $$"""
            $ErrorActionPreference = 'Stop'
            $ProgressPreference = 'SilentlyContinue'
            try {
                $signature = Get-AuthenticodeSignature -LiteralPath $env:AGENT_S_UPDATE_CATALOG
                if ($signature.Status -ne 'Valid') {
                    throw "Update catalog signature status: $($signature.Status) ($($signature.StatusMessage))"
                }
                {{signerCheck}}
                $validation = Test-FileCatalog -Path $env:AGENT_S_UPDATE_PAYLOAD -CatalogFilePath $env:AGENT_S_UPDATE_CATALOG
                if ($validation -ne 'Valid') { throw "Update package catalog validation: $validation" }
            }
            catch {
                [Console]::Error.WriteLine($_.ToString())
                exit 1
            }
            exit 0
            """;
        powerShell.ArgumentList.Add(Convert.ToBase64String(Encoding.Unicode.GetBytes(command)));
        using var process = Process.Start(powerShell)
            ?? throw new InvalidOperationException("Could not verify the update signature.");
        var readError = process.StandardError.ReadToEndAsync(cancelToken);
        string error;
        try
        {
            await process.WaitForExitAsync(cancelToken);
            error = (await readError).Trim();
        }
        catch (OperationCanceledException)
        {
            if (!process.HasExited) process.Kill();
            throw;
        }
        if (process.ExitCode != 0)
        {
            var message = $"Could not verify the signed Agent S update (PowerShell exit code {process.ExitCode}).";
            if (error.Length > 0) message += $" {error}";
            throw new InvalidDataException(message);
        }
    }
}
