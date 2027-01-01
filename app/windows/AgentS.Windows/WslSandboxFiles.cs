using System.Text.Json;
using System.Text.Json.Serialization;

namespace AgentS.Windows;

internal sealed record SandboxFile(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("directory")] bool IsDirectory,
    [property: JsonPropertyName("size")] long Size);

internal sealed record SandboxFolder(
    [property: JsonPropertyName("entries")] SandboxFile[] Entries,
    [property: JsonPropertyName("truncated")] bool Truncated);

internal static partial class WslComputer
{
    public const int SandboxFileLimit = 25_000_000;

    private static string[] SandboxFileArguments(string operation, string path)
    {
        var script = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Guest", "sandbox-files.py"));
        return AsAgent("/usr/bin/python3", "-c", script.Replace("\r\n", "\n"), operation, path);
    }

    public static async Task<bool> SandboxFilesAvailable(CancellationToken token)
    {
        if (!PrivateComputer.UsesWsl) return false;
        var result = await Exec(["--list", "--running", "--quiet"], TimeSpan.FromSeconds(10), token);
        return result.Exit == 0 && result.Output.Replace("\0", "").Split('\n', StringSplitOptions.TrimEntries)
            .Contains(Distro, StringComparer.OrdinalIgnoreCase);
    }

    public static async Task<SandboxFolder> ListSandboxFiles(string path, CancellationToken token)
    {
        var json = await PrivateComputer.Run(WslExe, SandboxFileArguments("list", path), 2_000_000,
            TimeSpan.FromSeconds(20), "Couldn't read this sandbox folder.", token);
        return JsonSerializer.Deserialize<SandboxFolder>(json) ?? throw new PrivateComputerException("Couldn't read this sandbox folder.");
    }

    public static async Task<byte[]> ReadSandboxFile(string path, bool preview, CancellationToken token)
    {
        var output = await PrivateComputer.Run(WslExe, SandboxFileArguments(preview ? "preview" : "download", path),
            4 * (((preview ? 2_000_000 : SandboxFileLimit) + 2) / 3), TimeSpan.FromSeconds(40),
            "Couldn't read this sandbox file. It may have moved or exceeded the size limit.", token);
        return Convert.FromBase64String(output);
    }

    public static async Task UploadSandboxFile(string name, Stream source, CancellationToken token)
    {
        if (source.Length > SandboxFileLimit) throw new PrivateComputerException("Choose a file no larger than 25 MB.");
        var bytes = new byte[(int)source.Length];
        await source.ReadExactlyAsync(bytes, token);
        if (source.ReadByte() != -1) throw new PrivateComputerException("The file changed while it was being copied.");
        var result = await Exec(SandboxFileArguments("upload", name), TimeSpan.FromSeconds(45), token,
            input: Convert.ToBase64String(bytes));
        if (result.Exit != 0) throw new PrivateComputerException("Couldn't upload the file. Check that the sandbox folder still exists and the name is free.");
    }
}
