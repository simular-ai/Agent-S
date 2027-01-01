using System.Text.Json;
using AgentS.Core;
using global::Windows.Security.Credentials;

namespace AgentS.Windows;

internal static class Secrets
{
    private const string Resource = "ai.simular.agent-s.windows.sai";
    private const string OpenRouterResource = "ai.simular.agent-s.windows.openrouter";
    public static string? Read() => Read(Resource);
    public static void Save(string key) => new PasswordVault().Add(new PasswordCredential(Resource, "api-key", key));
    public static void Delete() => Delete(Resource);

    /// <summary>The OpenRouter key; only the app's loopback proxy uses it, agents never see it.</summary>
    public static string? ReadOpenRouter() => Read(OpenRouterResource);
    public static void SaveOpenRouter(string key) => new PasswordVault().Add(new PasswordCredential(OpenRouterResource, "api-key", key));
    public static void DeleteOpenRouter() => Delete(OpenRouterResource);

    /// <summary>The Simular Box key; given to Claude Code only through its environment for Box's MCP server.</summary>
    private const string BoxResource = "ai.simular.agent-s.windows.box";
    public static string? ReadBox() => Read(BoxResource);
    public static void SaveBox(string key) => new PasswordVault().Add(new PasswordCredential(BoxResource, "api-key", key));
    public static void DeleteBox() => Delete(BoxResource);

    private const string GitHubResource = "ai.simular.agent-s.windows.github";
    public static string? ReadGitHub() => Read(GitHubResource);
    public static void SaveGitHub(string key) => new PasswordVault().Add(new PasswordCredential(GitHubResource, "api-key", key));
    public static void DeleteGitHub() => Delete(GitHubResource);

    private static string? Read(string resource)
    {
        try
        {
            var credential = new PasswordVault().Retrieve(resource, "api-key");
            credential.RetrievePassword();
            return credential.Password;
        }
        catch (System.Runtime.InteropServices.COMException error) when ((uint)error.HResult == 0x80070490)
        { return null; }
    }
    private static void Delete(string resource)
    {
        var key = Read(resource);
        if (key is not null) new PasswordVault().Remove(new PasswordCredential(resource, "api-key", key));
    }
}

internal sealed class HistoryStore(string fileName = "conversations.json")
{
    /// <summary>Conversations and settings. AGENT_S_DATA_DIR points them elsewhere (fresh-install previews and smoke tests); the Private computer, CLI profiles and keys are unaffected.</summary>
    public static string DataFolder => Environment.GetEnvironmentVariable("AGENT_S_DATA_DIR") is { Length: > 0 } custom
        ? custom : AppIdentity.LocalFolder;
    private readonly string path = Path.Combine(DataFolder, fileName);
    private readonly SemaphoreSlim gate = new(1, 1);
    public async Task<List<T>> Read<T>()
    {
        if (!File.Exists(path)) return [];
        // Refuse a corrupt/unreasonably large file without silently overwriting it.
        if (new FileInfo(path).Length > 20_000_000) throw new IOException("Conversation history is too large to open.");
        return JsonSerializer.Deserialize<List<T>>(await File.ReadAllTextAsync(path)) ?? [];
    }
    public async Task Save<T>(IEnumerable<T> conversations)
    {
        var json = JsonSerializer.Serialize(conversations);
        if (System.Text.Encoding.UTF8.GetByteCount(json) > 20_000_000) throw new IOException("Conversation history exceeds the storage limit.");
        await gate.WaitAsync();
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            await File.WriteAllTextAsync(path + ".tmp", json);
            // A reader can briefly hold the existing file open without delete sharing on Windows.
            // Keep the save gate while retrying so an older snapshot cannot replace a newer one.
            for (int attempt = 0; ; attempt++)
            {
                try { File.Move(path + ".tmp", path, true); break; }
                catch (Exception error) when (attempt < 6 &&
                    (error is IOException or UnauthorizedAccessException) && (error.HResult & 0xFFFF) is 5 or 32 or 33)
                { await Task.Delay(50 * (attempt + 1)); }
            }
        }
        finally { gate.Release(); }
    }
}
