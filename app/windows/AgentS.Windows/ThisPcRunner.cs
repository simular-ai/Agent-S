using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>
/// Runs "This PC" turns, like the macOS app's "This Mac": the installed Claude Code CLI on the PC itself, with
/// Agent S's own profile, the `pc` tool, and an app-owned command bridge.
/// </summary>
internal static class ThisPcRunner
{
    public static readonly Uri ClaudeSetup = new("https://code.claude.com/docs/en/setup");
    public static readonly Uri CodexSetup = new("https://developers.openai.com/codex/cli");
    public static readonly Uri DeepSeekSetup = new("https://github.com/simular-ai/Agent-S/tree/main/app/windows#this-pc");
    public static readonly Uri OpenRouterKeys = new("https://openrouter.ai/settings/keys");

    private static string LocalAppData => Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    /// <summary>No spaces in this path (usually), so the agent can type the tool's path plainly.</summary>
    private static string ToolsFolder => Path.Combine(LocalAppData, "Simular", "agent-s-tools");
    private static string ProfileFolder => Path.Combine(AppIdentity.LocalFolder, "claude-this-pc");
    /// <summary>The `pc` tool as Claude Code's Bash (Git Bash) runs it.</summary>
    public static string PcToolPath => Path.Combine(ToolsFolder, "pc").Replace('\\', '/');
    public static string ScreenshotPath => Path.Combine(ToolsFolder, ThisPcAgent.ScreenshotName);

    private static OpenRouterProxy? openRouter;

    /// <summary>The app's OpenRouter proxy (started once), shared by This PC turns and the Private computer's relay.</summary>
    public static OpenRouterProxy OpenRouterProxy()
    {
        openRouter ??= new OpenRouterProxy(Secrets.ReadOpenRouter, requiresZdr: () => AppSettings.Current.OpenRouterRequiresZdr);
        openRouter.Start();
        return openRouter;
    }

    /// <summary>Claude Code installed on this PC (npm, winget or the native installer), or null.</summary>
    public static string? FindClaude() => FindExecutable("claude.exe") ?? FindExecutable("claude.cmd");

    public static string? FindCodex() => FindExecutable("codex.exe", Path.Combine(LocalAppData, "Programs", "OpenAI", "Codex", "bin"));

    public static ProcessStartInfo ClaudeStartInfo()
    {
        var claude = FindClaude() ?? throw new PrivateComputerException("Install Claude Code on this PC.");
        if (Path.GetExtension(claude).Equals(".exe", StringComparison.OrdinalIgnoreCase)) return new(claude);
        // The npm .cmd shim requires a shell. Invoke its entry point directly so arguments stay literal.
        var entryPoint = Path.Combine(Path.GetDirectoryName(claude)!, "node_modules", "@anthropic-ai", "claude-code", "cli.js");
        if (!File.Exists(entryPoint) || FindExecutable("node.exe", Path.GetDirectoryName(claude)!) is not { } node)
            throw new PrivateComputerException("Install the native Claude Code CLI on this PC.");
        var start = new ProcessStartInfo(node);
        start.ArgumentList.Add(entryPoint);
        return start;
    }

    public static string? Missing(PrivateHarness harness) => harness switch
    {
        PrivateHarness.Codex when FindCodex() is null => "Install the Codex CLI on this PC.",
        PrivateHarness.DeepSeek when ThisPcDeepSeek.Find() is null => "Install Node.js and the pinned DeepSeek runtime on this PC.",
        PrivateHarness.ClaudeCode when FindClaude() is null => "Install Claude Code on this PC.",
        _ when FindGitBash() is null => "Install Git for Windows to use This PC tools.",
        _ => null,
    };

    public static string? FindExecutable(string name, params string[] extraFolders)
    {
        var folders = (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Append(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "bin"))
            .Append(Path.Combine(LocalAppData, "Microsoft", "WinGet", "Links"))
            .Append(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "npm"))
            .Concat(extraFolders);
        foreach (var folder in folders)
        {
            try { var path = Path.Combine(folder.Trim('"'), name); if (File.Exists(path)) return path; }
            catch (ArgumentException) { }
        }
        return null;
    }

    /// <summary>Git Bash, which Claude Code on Windows uses for its Bash tool.</summary>
    public static string? FindGitBash()
    {
        foreach (var root in new[] { Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                                     Path.Combine(LocalAppData, "Programs") })
        {
            var path = Path.Combine(root, "Git", "bin", "bash.exe");
            if (File.Exists(path)) return path;
        }
        return null;
    }

    /// <summary>Runs one turn using the selected host harness and the app's approval gate.</summary>
    public static async IAsyncEnumerable<HarnessEvent> Run(Conversation owner, string prompt, string? resume, string model,
        Func<ApprovalRequest, CancellationToken, Task<bool>> decide, [EnumeratorCancellation] CancellationToken cancellation)
    {
        var harness = owner.ThisPcHarness;
        if (Missing(harness) is { } missing) throw new PrivateComputerException(missing);
        InstallTools();

        string baseUrl = "", apiKey = "";
        if (owner.Provider == ModelProvider.OpenRouter)
        {
            if (Secrets.ReadOpenRouter() is null) throw new PrivateComputerException("Add your OpenRouter key in Accounts, then send again.");
            var proxy = OpenRouterProxy();
            (baseUrl, apiKey) = (proxy.BaseUrl, proxy.Token);
        }
        else if (owner.Provider == ModelProvider.Ollama)
        {
            (baseUrl, apiKey) = (HarnessCommand.OllamaUrl, "ollama");
            model = await HarnessRunner.ContextModel(model, cancellation);
        }

        if (harness != PrivateHarness.ClaudeCode)
        {
            var command = new ThisPcCommand(owner.Id, decide);
            var events = harness == PrivateHarness.Codex
                ? HostCodex.Run(FindCodex() ?? throw new PrivateComputerException("Install the Codex CLI."),
                    owner, prompt, resume, model, baseUrl, apiKey, new CommandHostTools(command.Run, ThisPcCommand.Instructions), "codex-this-pc", cancellation)
                : ThisPcDeepSeek.Run(ThisPcDeepSeek.Find() ?? throw new PrivateComputerException("Install the pinned DeepSeek runtime."),
                    owner, prompt, resume, model, baseUrl, apiKey, new CommandHostTools(command.RunForMcp, ThisPcCommand.Instructions), "deepseek-this-pc", cancellation);
            await foreach (var item in events) yield return item;
            yield break;
        }
        var bash = FindGitBash() ?? throw new PrivateComputerException("Install Git for Windows.");
        using var bridge = new ThisPcMcpBridge(new ThisPcCommand(owner.Id, decide).RunForMcp, cancellation);
        bridge.Start();
        Directory.CreateDirectory(ProfileFolder);

        bool usesAccount = owner.Provider == ModelProvider.ClaudeAccount;
        var start = ClaudeStartInfo();
        start.CreateNoWindow = true;
        start.RedirectStandardInput = start.RedirectStandardOutput = start.RedirectStandardError = true;
        start.StandardOutputEncoding = start.StandardErrorEncoding = Encoding.UTF8;
        start.WorkingDirectory = usesAccount ? ThisPcAccount.ClaudeProfile : Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        var workspaceCard = WorkspaceCard.Discover(start.WorkingDirectory);
        foreach (var argument in ThisPcAgent.ClaudeArguments(prompt, resume, PcToolPath, ThisPcAgent.McpConfig(bridge.Port), usesAccount, workspaceCard))
            start.ArgumentList.Add(argument);
        // Agent S's own Claude Code profile: the person's ~/.claude settings, hooks and credentials stay out of it.
        start.Environment["CLAUDE_CONFIG_DIR"] = ProfileFolder;
        start.Environment["CLAUDE_CODE_GIT_BASH_PATH"] = bash;
        start.Environment["AGENT_S_PC_TOKEN"] = bridge.Token;
        start.Environment["ENABLE_TOOL_SEARCH"] = "false";
        start.Environment["MCP_TOOL_TIMEOUT"] = "1800000";
        start.Environment["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = "1800000";
        foreach (var name in new[] { "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX" })
            start.Environment.Remove(name);
        if (usesAccount) ThisPcAccount.ConfigureClaudeTurn(start);
        else foreach (var (name, value) in ThisPcAgent.ModelEnvironment(owner.Provider, baseUrl, apiKey, model)) start.Environment[name] = value;

        bridge.CanRun = true;
        using var process = Process.Start(start) ?? throw new PrivateComputerException("Could not start Claude Code.");
        process.StandardInput.Close();
        var errors = new Queue<string>();
        var stderr = Task.Run(async () =>
        {
            while (await process.StandardError.ReadLineAsync() is { } line)
                lock (errors) { errors.Enqueue(line); if (errors.Count > 8) errors.Dequeue(); }
        });
        using var stop = cancellation.Register(() => { try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { } });
        bool finished = false;
        while (true)
        {
            string? line;
            try { line = await process.StandardOutput.ReadLineAsync(cancellation); }
            catch (OperationCanceledException) { break; }
            if (line is null) break;
            if (ThisPcAgent.HasUnexpectedClaudeTools(line))
            {
                bridge.CanRun = false;
                try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                throw new PrivateComputerException("This PC agents may only use Agent S's approved tools.");
            }
            foreach (var item in HarnessStream.Parse(PrivateHarness.ClaudeCode, line))
            {
                if (item is HarnessFinished) finished = true;
                yield return item;
            }
        }
        cancellation.ThrowIfCancellationRequested();
        await process.WaitForExitAsync(CancellationToken.None);
        await stderr;
        if (!finished)
        {
            string detail;
            lock (errors) detail = string.Join(' ', errors).Trim();
            throw new PrivateComputerException("Claude Code ended without finishing the turn"
                + (detail.Length > 0 ? $": {(detail.Length > 400 ? detail[^400..] : detail)}" : $" (exit code {process.ExitCode})."));
        }
    }

    private static readonly object toolsLock = new();

    /// <summary>Refresh the desktop tools so they receive app updates.</summary>
    /// <remarks>This PC agents run in parallel: one writer at a time, and a tool file is only rewritten when it changed.</remarks>
    private static void InstallTools()
    {
        lock (toolsLock) InstallToolsLocked();
    }

    private static void InstallToolsLocked()
    {
        Directory.CreateDirectory(ToolsFolder);
        foreach (var name in new[] { "pc", "pc.ps1" })
        {
            var text = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "PcTools", name));
            // Git Bash needs LF in the wrapper; PowerShell is fine either way.
            if (name == "pc") text = text.Replace("\r\n", "\n");
            var target = Path.Combine(ToolsFolder, name);
            if (File.Exists(target) && File.ReadAllText(target) == text) continue;
            File.WriteAllText(target, text, new UTF8Encoding(name != "pc"));
        }
    }
}
