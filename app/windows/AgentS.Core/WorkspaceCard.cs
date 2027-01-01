using System.Text;
using System.Text.Json;

namespace AgentS.Core;

/// <summary>The project facts shared by the workspace file and the host harness prompts.</summary>
public sealed record WorkspaceCard(string RepoPath, string Machine, string BuildCommand, string TestCommand, string MergeRule)
{
    public const string FileName = "AGENTS.md";
    public const string StandingMergeRule = "Never merge a pull request without asking the user first.";
    private const string MemoryGuard = "Your saved notes are already in your prompt. Do not look for them, or for any memory file, on disk: nothing on this machine's filesystem is your memory.";

    public string Markdown => string.Join('\n', "# This project", "",
        "Written once by Agent S the first time an agent worked in this folder. Edit it freely: Agent S never replaces it.", "",
        Facts("none — this is the agent's own working folder, not a checked-out project. Ask the user which project to work in."),
        "", MemoryGuard, "");

    public string PromptSection => string.Join('\n', "Where you are working:",
        Facts("none — this folder is not a checked-out project. Ask the user which project to work in."), MemoryGuard);

    private string Facts(string emptyRepository)
    {
        var repository = RepoPath.Length == 0 ? $"- Repository: {emptyRepository}" :
            $"- Repository: {RepoPath}\n- Notes: start with the notes the repository keeps (`LESSONS.md`, `README.md`) before changing code.";
        return string.Join('\n', repository, $"- Machine: {Machine}",
            $"- Build: {(BuildCommand.Length == 0 ? "not detected — ask the user" : BuildCommand)}",
            $"- Test: {(TestCommand.Length == 0 ? "not detected — ask the user" : TestCommand)}", $"- Merging: {MergeRule}");
    }

    public static WorkspaceCard Discover(string folder)
    {
        var root = FindRepository(folder);
        var (build, test) = root is null ? ("", "") : FindCommands(root);
        return new(root ?? "", $"{Environment.MachineName} — {Environment.OSVersion.VersionString}", build, test, StandingMergeRule);
    }

    /// <summary>Try to install the card without blocking a turn when the workspace is unwritable.</summary>
    public static bool Install(string folder)
    {
        try { return !Path.Exists(Path.Combine(folder, FileName)) && Discover(folder).WriteIfAbsent(folder); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { return false; }
    }

    public bool WriteIfAbsent(string folder)
    {
        Directory.CreateDirectory(folder);
        var target = Path.Combine(folder, FileName);
        if (Path.Exists(target)) return false;

        var temporary = Path.Combine(folder, $".{FileName}.{Guid.NewGuid():N}.tmp");
        var bytes = Encoding.UTF8.GetBytes(Markdown);
        var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        try
        {
            using (stream)
            {
                stream.Write(bytes);
                stream.Flush(flushToDisk: true);
            }
            // Publish the complete file within the same directory, without replacing an existing entry.
            File.Move(temporary, target, overwrite: false);
            return true;
        }
        catch (IOException) when (Path.Exists(target)) { return false; }
        finally { File.Delete(temporary); }
    }

    /// <summary>Read an existing card for a harness whose workspace discovery is disabled.</summary>
    public static string? Read(string folder)
    {
        const int maxCharacters = 32 * 1024;
        var path = Path.Combine(folder, FileName);
        try
        {
            if ((File.GetAttributes(path) & (FileAttributes.Directory | FileAttributes.ReparsePoint)) != 0) return null;
            using var reader = new StreamReader(path);
            var text = new char[maxCharacters];
            int count = reader.ReadBlock(text);
            return count == 0 ? null : new string(text, 0, count);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { return null; }
    }

    private static string? FindRepository(string folder)
    {
        var home = Path.TrimEndingDirectorySeparator(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile));
        var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        DirectoryInfo? directory = new(folder);
        for (int depth = 0; depth < 8 && directory is not null; depth++, directory = directory.Parent)
        {
            if (string.Equals(Path.TrimEndingDirectorySeparator(directory.FullName), home, comparison)) break;
            if (Path.Exists(Path.Combine(directory.FullName, ".git"))) return directory.FullName;
        }
        return null;
    }

    private static readonly HashSet<string> SkippedFolders = new(StringComparer.OrdinalIgnoreCase)
    {
        "node_modules", "build", "dist", "target", "Pods", "vendor", "Library", "bin", "obj",
    };

    private static readonly EnumerationOptions ProjectEntries = new()
    {
        IgnoreInaccessible = true,
        AttributesToSkip = FileAttributes.ReparsePoint,
    };

    private static (string Build, string Test) FindCommands(string root)
    {
        var folders = new Queue<(string Path, int Depth)>();
        folders.Enqueue((root, 0));
        for (int scanned = 0; scanned < 200 && folders.TryDequeue(out var folder); scanned++)
        {
            try
            {
                if (ReadCommands(folder.Path) is { } commands)
                {
                    var relative = Path.GetRelativePath(root, folder.Path).Replace('\\', '/');
                    string InProjectFolder(string command) => command.Length == 0 || relative == "." ? command : $"{command} (in {relative})";
                    return (InProjectFolder(commands.Build), InProjectFolder(commands.Test));
                }
                if (folder.Depth == 2) continue;
                foreach (var child in Directory.EnumerateDirectories(folder.Path, "*", ProjectEntries).Order(StringComparer.Ordinal))
                {
                    if (folders.Count + scanned >= 199) break;
                    var name = Path.GetFileName(child);
                    if (!name.StartsWith('.') && !SkippedFolders.Contains(name) && !Path.Exists(Path.Combine(child, ".git")))
                        folders.Enqueue((child, folder.Depth + 1));
                }
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
        }
        return ("", "");
    }

    private static (string Build, string Test)? ReadCommands(string folder)
    {
        bool HasFile(string name) => File.Exists(Path.Combine(folder, name));

        var dotnetProject = Directory.EnumerateFiles(folder, "*", ProjectEntries)
            .Select(Path.GetFileName).OfType<string>()
            .Where(name => Path.GetExtension(name).ToLowerInvariant() is ".sln" or ".slnx" or ".csproj")
            .OrderBy(name => name.EndsWith(".csproj", StringComparison.OrdinalIgnoreCase))
            .ThenBy(name => name, StringComparer.Ordinal).FirstOrDefault();
        if (dotnetProject is not null)
        {
            // This PC's command tool runs Git Bash. Quote the path literally, including shell metacharacters.
            var projectArgument = $"'./{dotnetProject.Replace("'", "'\"'\"'", StringComparison.Ordinal)}'";
            return ($"dotnet build {projectArgument}", $"dotnet test {projectArgument}");
        }
        if (HasFile("Package.swift")) return ("swift build", "swift test");
        if (HasFile("Cargo.toml")) return ("cargo build", "cargo test");
        if (HasFile("go.mod")) return ("go build ./...", "go test ./...");
        if (HasFile("package.json") && NodeCommands(Path.Combine(folder, "package.json")) is { } node) return node;
        if (HasFile("Makefile"))
        {
            var hasTest = File.ReadLines(Path.Combine(folder, "Makefile"))
                .Any(line => line.StartsWith("test:", StringComparison.Ordinal) || line.StartsWith("test :", StringComparison.Ordinal));
            return ("make", hasTest ? "make test" : "");
        }
        return null;
    }

    private static (string Build, string Test)? NodeCommands(string path)
    {
        try
        {
            using var stream = File.OpenRead(path);
            using var document = JsonDocument.Parse(stream);
            if (document.RootElement.ValueKind != JsonValueKind.Object ||
                !document.RootElement.TryGetProperty("scripts", out var scripts) || scripts.ValueKind != JsonValueKind.Object)
                return null;
            var build = scripts.TryGetProperty("build", out var buildScript) && buildScript.ValueKind == JsonValueKind.String ? "npm run build" : "";
            var test = scripts.TryGetProperty("test", out var testScript) && testScript.ValueKind == JsonValueKind.String ? "npm test" : "";
            return build.Length == 0 && test.Length == 0 ? null : (build, test);
        }
        catch (JsonException) { return null; }
    }
}
