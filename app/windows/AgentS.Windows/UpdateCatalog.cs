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

        var powerShell = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,
            "WindowsPowerShell", "v1.0", "powershell.exe"))
        {
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        foreach (var arg in new[] { "-NoProfile", "-NonInteractive", "-EncodedCommand" })
            powerShell.ArgumentList.Add(arg);
        powerShell.Environment["AGENT_S_UPDATE_CATALOG"] = catalog;
        powerShell.Environment["AGENT_S_UPDATE_PAYLOAD"] = payload;
#if UPDATE_CATALOG_TEST
        if (testSigner is not null) powerShell.Environment["AGENT_S_CATALOG_TEST_SIGNER"] = testSigner;
#endif
        var signerCheck = """
            if (!$signature.TimeStamperCertificate -or
                $signature.SignerCertificate.Subject -notmatch '(?:^|,\s*)O="Simular, Inc\."(?:,|$)') { exit 1 }
            """;
#if UPDATE_CATALOG_TEST
        if (testSigner is not null)
            signerCheck = """
                if ($signature.SignerCertificate.Thumbprint -cne $env:AGENT_S_CATALOG_TEST_SIGNER) { exit 1 }
                """;
#endif
        var command = $$"""
            $ErrorActionPreference = 'Stop'
            $signature = Get-AuthenticodeSignature -LiteralPath $env:AGENT_S_UPDATE_CATALOG
            if ($signature.Status -ne 'Valid') { exit 1 }
            {{signerCheck}}
            if ((Test-FileCatalog -Path $env:AGENT_S_UPDATE_PAYLOAD -CatalogFilePath $env:AGENT_S_UPDATE_CATALOG) -ne 'Valid') { exit 1 }
            exit 0
            """;
        powerShell.ArgumentList.Add(Convert.ToBase64String(Encoding.Unicode.GetBytes(command)));
        using var process = Process.Start(powerShell)
            ?? throw new InvalidOperationException("Could not verify the update signature.");
        try { await process.WaitForExitAsync(cancelToken); }
        catch (OperationCanceledException) { if (!process.HasExited) process.Kill(); throw; }
        if (process.ExitCode != 0) throw new InvalidDataException("Could not verify the signed Agent S update.");
    }
}
