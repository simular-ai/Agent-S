using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>
/// Runs Simular Box turns, as on macOS: Claude Code with Box's MCP server as its only tool source, or Codex and
/// DeepSeek with Box's tools routed by the app (chosen and scoped by the shared core). No local tools. The Box is the sandbox, so tool uses don't ask on this PC.
/// </summary>
internal static class BoxRunner
{
    private static string ProfileFolder => Path.Combine(AppIdentity.LocalFolder, "claude-box");

    private static readonly BoxClient screenClient = new(BoxAccount.Token);

    public static BoxClient? Client() => BoxAccount.Connected ? screenClient : null;

    /// <summary>What a Box turn with <paramref name="harness"/> still needs on this PC, or null.</summary>
    public static string? Missing(PrivateHarness harness) => harness switch
    {
        PrivateHarness.Codex when ThisPcRunner.FindCodex() is null => "Install the Codex CLI on this PC first, then send again.",
        PrivateHarness.DeepSeek when ThisPcDeepSeek.Find() is null => "Install Node.js and the pinned DeepSeek runtime on this PC first, then send again.",
        PrivateHarness.ClaudeCode when ThisPcRunner.FindClaude() is null => "Install Claude Code on this PC first, then send again.",
        _ => null,
    };

    /// <summary>Runs one Box turn with the agent's harness. Codex and DeepSeek get Box's tools through the app.</summary>
    public static async IAsyncEnumerable<HarnessEvent> Run(Conversation owner, string prompt, string? resume, string model,
        [EnumeratorCancellation] CancellationToken cancellation)
    {
        var harness = owner.ThisPcHarness;
        if (harness == PrivateHarness.ClaudeCode)
        {
            await foreach (var item in RunClaude(owner, prompt, resume, model, cancellation)) yield return item;
            yield break;
        }
        if (Missing(harness) is { } missing) throw new PrivateComputerException(missing);

        string baseUrl = "", apiKey = "";
        if (owner.Provider == ModelProvider.OpenRouter)
        {
            if (Secrets.ReadOpenRouter() is null) throw new PrivateComputerException("Add your OpenRouter key in Accounts, then send again.");
            var proxy = ThisPcRunner.OpenRouterProxy();
            (baseUrl, apiKey) = (proxy.BaseUrl, proxy.Token);
        }
        else if (owner.Provider == ModelProvider.Ollama)
        {
            (baseUrl, apiKey) = (HarnessCommand.OllamaUrl, "ollama");
            model = await HarnessRunner.ContextModel(model, cancellation);
        }
        // A Codex account brings its own session and model, so there is no proxy URL or key.

        // Its own connection, so a long tool call doesn't hold up the live screen. It reads the
        // current credential for each request, so a renewal mid-turn is used rather than an old token,
        // but a turn never crosses to a different connection if the person signs in or out mid-turn.
        var generation = BoxAccount.Generation;
        using var client = new BoxClient(async token =>
        {
            var value = await BoxAccount.Token(token);
            if (BoxAccount.Generation != generation)
                throw new BoxException("The Simular Box connection changed. Send the task again.");
            return value;
        });
        BoxAgentTools tools;
        try { tools = await BoxAgentTools.Load(client, App.Core, owner.BoxName, cancellation); }
        catch (BoxException error) { throw new PrivateComputerException(error.Message); }
        var hostTools = new BoxHostTools(tools, owner.BoxName);

        var events = harness == PrivateHarness.Codex
            ? HostCodex.Run(ThisPcRunner.FindCodex()!, owner, prompt, resume, model, baseUrl, apiKey, hostTools, "codex-box", cancellation)
            : ThisPcDeepSeek.Run(ThisPcDeepSeek.Find()!.Value, owner, prompt, resume, model, baseUrl, apiKey, hostTools, "deepseek-box", cancellation);
        await foreach (var item in events) yield return item;
    }

    /// <summary>A Claude Code Box turn: the CLI with Box's MCP server as its only tool source.</summary>
    private static async IAsyncEnumerable<HarnessEvent> RunClaude(Conversation owner, string prompt, string? resume, string model,
        [EnumeratorCancellation] CancellationToken cancellation)
    {
        if (ThisPcRunner.FindClaude() is null) throw new PrivateComputerException("Install Claude Code on this PC first, then send again.");
        var generation = BoxAccount.Generation;
        var boxKey = await BoxAccount.Token(cancellation);
        if (BoxAccount.Generation != generation)
            throw new PrivateComputerException("The Simular Box connection changed. Send the task again.");

        bool usesAccount = owner.Provider == ModelProvider.ClaudeAccount;
        string baseUrl = "", apiKey = "";
        if (owner.Provider == ModelProvider.OpenRouter)
        {
            if (Secrets.ReadOpenRouter() is null) throw new PrivateComputerException("Add your OpenRouter key in Accounts, then send again.");
            var proxy = ThisPcRunner.OpenRouterProxy();
            (baseUrl, apiKey) = (proxy.BaseUrl, proxy.Token);
        }
        else if (owner.Provider == ModelProvider.Ollama)
        {
            (baseUrl, apiKey) = (HarnessCommand.OllamaUrl, "ollama");
            model = await HarnessRunner.ContextModel(model, cancellation);
        }
        // With a Claude Code account the CLI uses its own signed-in profile and model.

        Directory.CreateDirectory(ProfileFolder);
        // The config names the key's variable only; the key itself stays in the environment.
        var mcpConfig = Path.Combine(ProfileFolder, "box-mcp.json");
        await File.WriteAllTextAsync(mcpConfig, Box.McpConfig, cancellation);

        // As on This PC: the npm .cmd shim can't be started directly; ClaudeStartInfo uses its node entry point.
        var start = ThisPcRunner.ClaudeStartInfo();
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        start.RedirectStandardInput = start.RedirectStandardOutput = start.RedirectStandardError = true;
        start.StandardOutputEncoding = start.StandardErrorEncoding = Encoding.UTF8;
        // Keep the Box agent's own work directory; the account profile only supplies the CLI's sign-in.
        start.WorkingDirectory = ProfileFolder;
        foreach (var argument in Box.ClaudeArguments(prompt, resume, mcpConfig, owner.BoxName, usesAccount)) start.ArgumentList.Add(argument);
        start.Environment["CLAUDE_CONFIG_DIR"] = ProfileFolder;
        start.Environment["BOX_TOKEN"] = boxKey;
        if (ThisPcRunner.FindGitBash() is { } bash) start.Environment["CLAUDE_CODE_GIT_BASH_PATH"] = bash;
        if (usesAccount) start.Environment["ENABLE_TOOL_SEARCH"] = "false";
        foreach (var name in new[] { "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX" })
            start.Environment.Remove(name);
        // As on This PC: an account turn uses the shared signed-in Claude Code profile and native inference.
        if (usesAccount) ThisPcAccount.ConfigureClaudeTurn(start);
        else foreach (var (name, value) in ThisPcAgent.ModelEnvironment(owner.Provider, baseUrl, apiKey, model)) start.Environment[name] = value;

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
            lock (errors) detail = string.Join(' ', errors).Trim().Replace(boxKey, "•••");
            throw new PrivateComputerException("Claude Code ended without finishing the turn"
                + (detail.Length > 0 ? $": {(detail.Length > 400 ? detail[^400..] : detail)}" : $" (exit code {process.ExitCode})."));
        }
    }
}
