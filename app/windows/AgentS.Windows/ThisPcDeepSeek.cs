using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text.Json;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>Runs DeepSeek's restricted SDK profile with its tools (This PC's command or a Box's) exposed through a per-turn MCP bridge.</summary>
internal static class ThisPcDeepSeek
{
    public static string RuntimeFolder => Path.Combine(AppIdentity.LocalFolder, "DeepSeekRuntime");

    public static (string Node, string Entry)? Find()
    {
        // The pinned runtime ships beside the app; AGENT_S_DSH_RUNTIME and the data folder cover
        // development builds and installs set up before the bundled runtime.
        foreach (var root in Roots())
            if (Pinned(root, Path.Combine(root, "bin", "node.exe")) is { } runtime) return runtime;
        // A Node the person installed can run the pinned packages in the data folder.
        return Pinned(RuntimeFolder, ThisPcRunner.FindExecutable("node.exe", Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "nodejs")));
    }

    /// <summary>The runtime folders to try, most specific first.</summary>
    private static IEnumerable<string> Roots()
    {
        if (!AppIdentity.IsRelease && Environment.GetEnvironmentVariable("AGENT_S_DSH_RUNTIME") is { Length: > 0 } dev)
            yield return dev;
        yield return Path.Combine(AppContext.BaseDirectory, "DeepSeekRuntime");
        yield return RuntimeFolder;
    }

    /// <summary>The pinned dsh in <paramref name="root"/> run by <paramref name="node"/>, or null when it isn't usable.</summary>
    private static (string Node, string Entry)? Pinned(string root, string? node)
    {
        var package = Path.Combine(root, "node_modules", "@deepseek-ai", "dsh");
        if (node is null || !File.Exists(node) || !File.Exists(Path.Combine(package, "package.json"))) return null;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(package, "package.json")));
            if (doc.RootElement.String("version") != HarnessCommand.DeepSeekVersion ||
                doc.RootElement.Get("bin").String("dsh") is not { } bin) return null;
            var entry = Path.GetFullPath(Path.Combine(package, bin));
            return entry.StartsWith(Path.GetFullPath(package) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) &&
                File.Exists(entry) ? (node, entry) : null;
        }
        catch (Exception error) when (error is IOException or ArgumentException or JsonException) { return null; }
    }

    public static async IAsyncEnumerable<HarnessEvent> Run((string Node, string Entry) runtime, Conversation owner,
        string prompt, string? resume, string model, string modelUrl, string key, HostTools tools, string folder,
        [EnumeratorCancellation] CancellationToken token)
    {
        if (!Guid.TryParse(owner.Id, out var agentId)) throw new PrivateComputerException("The agent ID is invalid.");
        var root = Path.Combine(AppIdentity.LocalFolder, folder, agentId.ToString("N"), owner.Provider.ToString());
        var work = Directory.CreateDirectory(Path.Combine(root, "work")).FullName;
        var home = Directory.CreateDirectory(Path.Combine(root, "profile")).FullName;
        var sessions = Directory.CreateDirectory(Path.Combine(root, "sessions")).FullName;
        var patch = Path.Combine(home, "tools.patch.yml");
        var assets = Path.Combine(AppContext.BaseDirectory, "DeepSeekRuntime");
        File.Copy(Path.Combine(assets, "this-pc.patch.yml"), patch, overwrite: true);
        File.Copy(Path.Combine(assets, "deepseek-live-text.mjs"), Path.Combine(home, "deepseek-live-text.mjs"), overwrite: true);

        bool thisPc = tools is CommandHostTools;
        tools = GitHubContextTools.AddTo(tools);
        using var tool = new HostToolsBridge(tools, token);
        tool.Start();
        var start = ThisPcRpc.StartInfo(runtime.Node, work, home);
        var resolver = new Uri(Path.Combine(assets, "deepseek-profile-resolver.mjs")).AbsoluteUri;
        foreach (var argument in new[] { "--import", resolver, runtime.Entry, "--profile", "sdk-minimal", "--patch", patch })
            start.ArgumentList.Add(argument);
        start.Environment["DSH_HOME"] = home;
        start.Environment["DSH_AGENTS_HOME"] = home;
        start.Environment["DSH_TELEMETRY_MODE"] = "DISABLED";
        start.Environment["AGENT_S_SDK"] = "1";
        start.Environment["AGENT_S_DSH_SESSIONS"] = sessions;
        start.Environment["AGENT_S_MODEL"] = model;
        start.Environment["AGENT_S_MODEL_URL"] = modelUrl + "/v1";
        start.Environment["AGENT_S_MODEL_TOKEN"] = key;
        start.Environment["AGENT_S_MODEL_CONTEXT"] = owner.Provider.ContextTokens().ToString(System.Globalization.CultureInfo.InvariantCulture);
        start.Environment["AGENT_S_MODEL_OUTPUT"] = owner.Provider.MaxOutputTokens().ToString(System.Globalization.CultureInfo.InvariantCulture);
        start.Environment["AGENT_S_PC_URL"] = $"http://127.0.0.1:{tool.Port}/mcp";
        start.Environment["AGENT_S_PC_AUTHORIZATION"] = "Bearer " + tool.Token;
        start.Environment["DSH_SYSTEM_PROMPT"] = thisPc
            ? tools.Instructions + "\n\n" + WorkspaceCard.Discover(work).PromptSection
            : tools.Instructions;

        await using var rpc = new ThisPcRpc(start, "DeepSeek");
        await rpc.Request("initialize", new { cwd = work, provider = "agent-s", model, maxTokens = owner.Provider.MaxOutputTokens() }, token);
        var sessionId = "session-" + Guid.NewGuid().ToString("D");
        if (resume?.StartsWith("session-", StringComparison.Ordinal) == true && Guid.TryParse(resume[8..], out _))
        {
            await rpc.Request("session/resume", new { sessionId = resume }, token);
            sessionId = resume;
        }
        tool.CanRun = true;
        var sent = await rpc.Request("session/prompt", new { sessionId, contentBlocks = new[] { new { type = "text", text = prompt } } }, token);
        var messageId = sent.String("messageId") ?? throw new PrivateComputerException("DeepSeek did not accept the message.");
        yield return new HarnessStarted(sessionId);

        bool committed = false, streaming = false;
        string? completion = null;
        var commits = new ConcurrentDictionary<string, TaskCompletionSource>();
        var turnEnded = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource Commit(string id) => commits.GetOrAdd(id, _ => new(TaskCreationOptions.RunContinuationsAsynchronously));
        async Task<bool> Steer(string text, CancellationToken cancellation)
        {
            if (completion is not null || System.Text.Encoding.UTF8.GetByteCount(text) > 65_536) return false;
            var reply = await rpc.Exchange("session/prompt", new
            {
                sessionId, contentBlocks = new[] { new { type = "text", text } },
            }, cancellation);
            if (reply is null) return false;
            if (reply.Value.String("messageId") is not { Length: > 0 } id)
                throw new PrivateComputerException("DeepSeek did not acknowledge the instruction.");
            try
            {
                var accepted = Commit(id).Task;
                await Task.WhenAny(accepted, turnEnded.Task).WaitAsync(cancellation);
                if (!accepted.IsCompleted)
                    throw new PrivateComputerException("DeepSeek did not confirm that the instruction reached the running turn.");
                return true;
            }
            finally { commits.TryRemove(id, out _); }
        }
        try
        {
            while (true)
            {
                var message = await rpc.Next(token);
                var p = message.Get("params");
                var method = message.String("method");
                if (method == "agent_s/stream")
                {
                    switch (p.String("type"))
                    {
                        case "ready":
                            streaming = true;
                            break;
                        case "delta" when committed && p.String("id") is { Length: > 0 } deltaId && p.String("text") is { Length: > 0 } delta:
                            yield return new HarnessTextDelta(deltaId, delta);
                            break;
                        case "snapshot" when committed && p.String("id") is { Length: > 0 } snapshotId && p.String("text") is { } snapshot:
                            yield return new HarnessTextSnapshot(snapshotId, snapshot);
                            break;
                    }
                    continue;
                }
                if (p.String("sessionId") != sessionId) continue;
                if (method == "session.status" && p.String("status") == "idle" && committed && completion is not null)
                {
                    tool.CanRun = false;
                    bool success = completion == "completed";
                    yield return new HarnessFinished(success ? null : "The DeepSeek turn did not complete. Check the selected model and provider.", !success);
                    yield break;
                }
                if (method != "session.event") continue;
                var item = p.Get("event");
                var data = item.Get("data");
                switch (item.String("type"))
                {
                    case "user/message" when data.String("id") is { Length: > 0 } id:
                        if (id == messageId)
                        {
                            if (committed) break;
                            committed = true;
                            yield return new HarnessSteering(Steer);
                        }
                        else if (committed) Commit(id).TrySetResult();
                        break;
                    case "turn/end" when committed:
                        completion = data.Get("reason").String("kind") ?? "unknown";
                        break;
                    case "assistant/message" when committed && data.Get("message").Get("content") is { ValueKind: JsonValueKind.Array } blocks:
                        if (!streaming)
                            foreach (var block in blocks.EnumerateArray())
                                if (block.String("type") == "text" && block.String("text") is { } text) yield return new HarnessText(text);
                        var usage = data.Get("usage");
                        if (usage.Get("inputTokens").TryInt(out int input) && usage.Get("outputTokens").TryInt(out int output))
                            yield return new HarnessUsage(input, output);
                        break;
                    case "tool/call" when committed && data.String("callId") is { } call && data.String("arguments") is { } args:
                        if (Shown(tools, call, data.String("name"), args) is { } shown) yield return shown;
                        break;
                    case "tool/result" when committed && item.String("surfaceOp") == "append":
                        var result = data.Get("message");
                        if (result.String("toolCallId") is { } toolId && result.Get("content") is { ValueKind: JsonValueKind.Array } parts)
                        {
                            var outputText = string.Join("\n", parts.EnumerateArray().Select(part => part.String("text")).OfType<string>());
                            yield return new HarnessToolResult(toolId, outputText[..Math.Min(outputText.Length, HarnessStream.MaxToolOutput)],
                                result.Get("isError").ValueKind == JsonValueKind.True);
                        }
                        break;
                }
            }
        }
        finally { turnEnded.TrySetResult(); }
    }

    /// <summary>The call as shown, by its tool name without DeepSeek's server prefix (agent_s__…).</summary>
    private static HarnessToolCall? Shown(HostTools tools, string call, string? name, string args)
    {
        JsonElement input;
        try { using var json = JsonDocument.Parse(string.IsNullOrWhiteSpace(args) ? "{}" : args); input = json.RootElement.Clone(); }
        catch (JsonException) { return null; }
        name ??= "";
        var bare = name.LastIndexOf("__", StringComparison.Ordinal) is var at and >= 0 ? name[(at + 2)..] : name;
        return tools.Describe(call, bare, input) ?? (bare == name ? null : tools.Describe(call, name, input));
    }
}
