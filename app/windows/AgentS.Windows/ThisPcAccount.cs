using System.Diagnostics;
using System.Text;
using System.Text.Json;
using AgentS.Core;

namespace AgentS.Windows;

internal static class ThisPcAccount
{
    private static readonly Dictionary<ModelProvider, Task> signIns = [];
    private static readonly string[] ClaudeOverrides =
    [
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_PROFILE",
        "ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_REFRESH_TOKEN", "CLAUDE_CODE_OAUTH_SCOPES", "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_USE_GATEWAY",
    ];
    private static readonly string[] CodexOverrides =
        ["OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "OPENAI_BASE_URL", "CHATGPT_BASE_URL"];

    public static string ClaudeProfile => Path.Combine(AppIdentity.LocalFolder, "claude-account");

    public static string CodexProfile(ModelProvider provider) =>
        Path.Combine(AppIdentity.LocalFolder, "codex-this-pc", provider.ToString());

    public static IReadOnlyList<string> CodexOptions { get; } =
        ["-c", "model_provider=\"openai\"", "-c", "forced_login_method=\"chatgpt\"",
            "-c", "cli_auth_credentials_store=\"auto\""];

    public static void ConfigureClaudeTurn(ProcessStartInfo start)
    {
        Configure(start, ModelProvider.ClaudeAccount);
        start.Environment["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false";
        start.Environment["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1";
        start.Environment["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1";
        start.Environment["CLAUDE_CODE_DISABLE_FILE_MENTIONS"] = "1";
        start.Environment["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] = "1";
    }

    private static (string Variable, string Folder, string[] Overrides) Profile(ModelProvider provider) => provider switch
    {
        ModelProvider.ClaudeAccount => ("CLAUDE_CONFIG_DIR", ClaudeProfile, ClaudeOverrides),
        ModelProvider.CodexAccount => ("CODEX_HOME", CodexProfile(provider), CodexOverrides),
        _ => throw new ArgumentOutOfRangeException(nameof(provider)),
    };

    private static void Configure(ProcessStartInfo start, ModelProvider provider)
    {
        var (variable, folder, overrides) = Profile(provider);
        Directory.CreateDirectory(folder);
        start.Environment[variable] = folder;
        foreach (var name in overrides) start.Environment.Remove(name);
    }

    private static ProcessStartInfo Command(ModelProvider provider, bool login)
    {
        var start = provider == ModelProvider.ClaudeAccount
            ? ThisPcRunner.ClaudeStartInfo()
            : new ProcessStartInfo(ThisPcRunner.FindCodex() ?? throw new PrivateComputerException("Install the Codex CLI on this PC."));
        string[] arguments = (provider, login) switch
        {
            (ModelProvider.ClaudeAccount, true) => ["auth", "login"],
            (ModelProvider.ClaudeAccount, false) => ["auth", "status", "--json"],
            (_, true) => ["login"],
            _ => [.. CodexOptions, "login", "status"],
        };
        foreach (var argument in arguments)
            start.ArgumentList.Add(argument);
        return start;
    }

    public static async Task<bool> IsSignedIn(ModelProvider provider, CancellationToken cancellation = default)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var start = Command(provider, login: false);
        Configure(start, provider);
        start.WorkingDirectory = Profile(provider).Folder;
        start.CreateNoWindow = true;
        start.RedirectStandardOutput = start.RedirectStandardError = true;
        start.StandardOutputEncoding = start.StandardErrorEncoding = Encoding.UTF8;
        using var process = Process.Start(start) ?? throw new PrivateComputerException($"Could not check {provider.AccountName()} sign-in.");
        using var stop = timeout.Token.Register(() =>
        {
            try { if (!process.HasExited) process.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) { }
        });
        var output = process.StandardOutput.ReadToEndAsync(timeout.Token);
        var errors = process.StandardError.ReadToEndAsync(timeout.Token);
        try
        {
            await Task.WhenAll(output, errors, process.WaitForExitAsync(timeout.Token));
            if (process.ExitCode == 1) return false;
            if (process.ExitCode != 0) throw new PrivateComputerException($"Could not check {provider.AccountName()} sign-in.");
            if (provider == ModelProvider.CodexAccount)
                return (output.Result + "\n" + errors.Result).Split('\n')
                    .Any(line => string.Equals(line.Trim(), "Logged in using ChatGPT", StringComparison.Ordinal));
            using var status = JsonDocument.Parse(output.Result);
            return status.RootElement.String("authMethod") == "claude.ai";
        }
        catch (Exception error) when (error is JsonException || error is OperationCanceledException && !cancellation.IsCancellationRequested)
        {
            throw new PrivateComputerException($"Could not check {provider.AccountName()} sign-in. Update the CLI and try again.");
        }
    }

    // Sign-in is started from the UI thread. A second dialog can wait for the same native login.
    public static Task SignIn(ModelProvider provider)
    {
        if (!signIns.TryGetValue(provider, out var login) || login.IsCompleted)
            signIns[provider] = login = RunSignIn(provider);
        return login;
    }

    private static async Task RunSignIn(ModelProvider provider)
    {
        var command = Command(provider, login: true);
        var (variable, folder, overrides) = Profile(provider);
        Directory.CreateDirectory(folder);
        // The native login can prompt in the console. Set its profile in that process only.
        static string Quote(string value) => "'" + value.Replace("'", "''") + "'";
        var script = $"$env:{variable} = {Quote(folder)}\n"
            + string.Join('\n', overrides.Select(name => $"Remove-Item -LiteralPath Env:{name} -ErrorAction SilentlyContinue")) + "\n"
            + $"& {Quote(command.FileName)} {string.Join(' ', command.ArgumentList.Select(Quote))}\n"
            + "if ($LASTEXITCODE -ne 0) { Read-Host 'Press Enter to close this window' | Out-Null }";
        var terminal = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "WindowsPowerShell", "v1.0", "powershell.exe"))
        {
            UseShellExecute = true,
            WorkingDirectory = folder,
            Arguments = "-NoLogo -NoProfile -EncodedCommand " + Convert.ToBase64String(Encoding.Unicode.GetBytes(script)),
            WindowStyle = ProcessWindowStyle.Normal,
        };
        using var process = Process.Start(terminal) ?? throw new PrivateComputerException($"Could not open {provider.AccountName()} sign-in.");
        await process.WaitForExitAsync();
    }
}
