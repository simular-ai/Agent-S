using System.Runtime.CompilerServices;
using System.Text.Json;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>Codex App Server runs without execution environments. Agent S runs its dynamic tools: This PC's command or a Box's tools.</summary>
internal static class HostCodex
{
    private static readonly object traceLock = new();
    private const string UnconfirmedToolResult = "Codex did not confirm receipt of the tool result. The approved action may already have run.";

    public static async IAsyncEnumerable<HarnessEvent> Run(string executable, Conversation owner, string prompt,
        string? resume, string model, string modelUrl, string key, HostTools tools, string folder,
        [EnumeratorCancellation] CancellationToken token)
    {
        var root = Path.Combine(AppIdentity.LocalFolder, folder);
        bool usesAccount = owner.Provider == ModelProvider.CodexAccount;
        bool thisPc = tools is CommandHostTools;
        tools = GitHubContextTools.AddTo(tools);
        var profile = ThisPcAccount.CodexProfile(owner.Provider);
        if (!Guid.TryParse(owner.Id, out var agentId)) throw new PrivateComputerException("The agent ID is invalid.");
        var work = Path.Combine(root, "work", agentId.ToString("N"));
        Directory.CreateDirectory(profile);
        Directory.CreateDirectory(work);
        if (thisPc) WorkspaceCard.Install(work);
        var start = ThisPcRpc.StartInfo(executable, work, profile);
        string provider = usesAccount ? "openai" : "agent_s_this_pc";
        start.Environment["CODEX_HOME"] = profile;
        foreach (var arg in new[]
        {
            "app-server", "--listen", "stdio://",
            "-c", "web_search=\"disabled\"", "-c", "mcp_servers={}",
            "--disable", "shell_tool", "--disable", "hooks", "--disable", "apps", "--disable", "plugins",
            "--disable", "remote_plugin", "--disable", "multi_agent_v2", "--disable", "code_mode",
            "--disable", "request_permissions_tool",
        }) start.ArgumentList.Add(arg);
        if (usesAccount)
        {
            foreach (var arg in ThisPcAccount.CodexOptions) start.ArgumentList.Add(arg);
        }
        else
        {
            start.Environment["AGENT_S_PROXY_KEY"] = key;
            foreach (var arg in new[]
            {
                "-c", $"model_provider=\"{provider}\"",
                "-c", $"model_providers.{provider}={{name=\"Agent S\",base_url=\"{modelUrl}/v1\",env_key=\"AGENT_S_PROXY_KEY\",wire_api=\"responses\",requires_openai_auth=false,supports_websockets=false}}",
            }) start.ArgumentList.Add(arg);
        }
        await using var rpc = new ThisPcRpc(start, "Codex");
        await rpc.Request("initialize", new
        {
            clientInfo = new { name = "agent_s", title = "Agent S", version = "1.0" },
            capabilities = new { experimentalApi = true, requestAttestation = false },
        }, token);
        await rpc.Write(new { jsonrpc = "2.0", method = "initialized" }, token);

        var options = new Dictionary<string, object>
        {
            ["modelProvider"] = provider, ["approvalPolicy"] = "never", ["sandbox"] = "read-only",
        };
        if (!usesAccount) options["model"] = model;
        JsonElement opened, thread;
        if (resume is not null)
        {
            if (!Guid.TryParse(resume, out _)) throw new PrivateComputerException("The saved Codex session is invalid.");
            options["threadId"] = resume;
            options["excludeTurns"] = true;
            opened = await rpc.Request("thread/resume", options, token);
            await rpc.Request("thread/settings/update", new { threadId = resume, environments = Array.Empty<object>() }, token);
            thread = (await rpc.Request("thread/read", new { threadId = resume }, token)).Get("thread");
        }
        else
        {
            options["cwd"] = work;
            options["environments"] = Array.Empty<object>();
            options["dynamicTools"] = tools.Definitions
                .Select(t => new { type = "function", name = t.Name, description = t.Description, inputSchema = t.InputSchema }).ToArray();
            options["developerInstructions"] = tools.Instructions;
            opened = await rpc.Request("thread/start", options, token);
            thread = opened.Get("thread");
        }

        var threadId = thread.String("id");
        if (!Guid.TryParse(threadId, out _) || (resume is not null && resume != threadId)
            || !StringComparer.OrdinalIgnoreCase.Equals(thread.String("cwd"), work)
            || thread.Get("environments") is not { ValueKind: JsonValueKind.Array } environments || environments.GetArrayLength() != 0
            || opened.String("modelProvider") != provider || opened.String("approvalPolicy") != "never"
            || opened.Get("sandbox").String("type") != "readOnly" || opened.Get("sandbox").Get("networkAccess").ValueKind != JsonValueKind.False)
            throw new PrivateComputerException("Codex could not start an isolated session. Update Codex and try again.");

        var turnOptions = new Dictionary<string, object>
        {
            ["threadId"] = threadId, ["input"] = new[] { new { type = "text", text = prompt, text_elements = Array.Empty<object>() } },
            ["environments"] = Array.Empty<object>(), ["approvalPolicy"] = "never",
            ["sandboxPolicy"] = new { type = "readOnly", networkAccess = false },
        };
        if (thisPc)
        {
            var context = new Dictionary<string, object>
            {
                ["agent-s-this-pc"] = new { kind = "application", value = ThisPcCommand.CodexHostGuidance },
            };
            // This PC turns have no Codex execution environment, so Codex cannot discover the file itself.
            if (WorkspaceCard.Read(work) is { } card)
                context["agent-s-workspace-card"] = new { kind = "application", value = card };
            turnOptions["additionalContext"] = context;
        }
        if (!usesAccount) turnOptions["model"] = model;
        var turn = await rpc.Request("turn/start", turnOptions, token);
        var turnId = turn.Get("turn").String("id") ?? throw new PrivateComputerException("Codex did not start a turn.");
        var pending = new Dictionary<string, (string Text, bool Success)>(StringComparer.Ordinal);
        bool unconfirmed = false;
        yield return new HarnessStarted(threadId!);
        yield return new HarnessSteering(async (text, cancellation) =>
        {
            var result = await rpc.Exchange("turn/steer", new
            {
                threadId, expectedTurnId = turnId,
                input = new[] { new { type = "text", text, text_elements = Array.Empty<object>() } },
            }, cancellation);
            if (result is null) return false;
            if (result.Value.String("turnId") != turnId)
                throw new PrivateComputerException("Codex did not acknowledge the instruction for this turn.");
            return true;
        });

        while (true)
        {
            var message = await rpc.Next(token);
            var method = message.String("method");
            var p = message.Get("params");
            bool matching = p.String("threadId") == threadId && p.String("turnId") == turnId;
            if (method is not null && message.Get("id") is { ValueKind: not JsonValueKind.Undefined } id)
            {
                string? toolName = p.String("tool"), call = p.String("callId");
                var arguments = p.Get("arguments");
                var shown = matching && method == "item/tool/call" && toolName is not null && call is not null
                    && p.Get("namespace").ValueKind is JsonValueKind.Undefined or JsonValueKind.Null
                    ? tools.Describe(call, toolName, arguments) : null;
                if (shown is null || pending.ContainsKey(shown.Id))
                {
                    await rpc.Write(new { jsonrpc = "2.0", id, error = new { code = -32601, message = "Agent S does not allow this request." } }, token);
                    continue;
                }

                Action<string>? trace = AppIdentity.IsRelease ? null : stage => Trace(root, turnId, shown.Id, stage);
                trace?.Invoke("requested");
                yield return shown;
                var result = await tools.Run(toolName!, arguments, token, trace);
                var items = new List<object> { new { type = "inputText", text = result.Text } };
                foreach (var image in result.Images) items.Add(new { type = "inputImage", imageUrl = $"data:{image.MimeType};base64,{image.Base64}" });
                await rpc.Write(new { jsonrpc = "2.0", id, result = new { success = result.Success, contentItems = items } }, token);
                pending.Add(shown.Id, (result.Text, result.Success));
                trace?.Invoke($"result-written success={result.Success} text-length={result.Text.Length} images={result.Images.Count}");
                continue;
            }

            if (p.String("threadId") != threadId) continue;
            switch (method)
            {
                case "item/agentMessage/delta" when matching && p.String("itemId") is { } itemId && p.String("delta") is { } delta:
                    yield return new HarnessTextDelta(itemId, delta);
                    break;
                case "item/completed" when matching && p.Get("item") is var item && item.String("type") == "agentMessage"
                    && item.String("id") is { } responseId && item.String("text") is { } answer:
                    yield return new HarnessTextSnapshot(responseId, answer);
                    break;
                case "item/completed" when matching && p.Get("item") is var tool && tool.String("type") == "dynamicToolCall"
                    && tool.String("id") is { } completedCall && pending.Remove(completedCall, out var sent):
                    bool confirmed = tool.Get("success").ValueKind == (sent.Success ? JsonValueKind.True : JsonValueKind.False)
                        && tool.Get("contentItems") is { ValueKind: JsonValueKind.Array } content
                        && content.EnumerateArray().Any(i => i.String("type") == "inputText" && i.String("text") == sent.Text);
                    if (!AppIdentity.IsRelease) Trace(root, turnId, completedCall, $"codex-completed confirmed={confirmed}");
                    unconfirmed |= !confirmed;
                    yield return new HarnessToolResult(completedCall,
                        confirmed ? sent.Text[..Math.Min(sent.Text.Length, HarnessStream.MaxToolOutput)] : UnconfirmedToolResult,
                        !confirmed || !sent.Success);
                    break;
                case "thread/tokenUsage/updated" when matching && p.Get("tokenUsage").Get("last") is var last
                    && last.Get("inputTokens").TryInt(out var input) && last.Get("outputTokens").TryInt(out var output):
                    yield return new HarnessUsage(input, output);
                    break;
                case "turn/completed" when p.Get("turn") is var completed && completed.String("id") == turnId:
                    foreach (var outstanding in pending.Keys)
                    {
                        if (!AppIdentity.IsRelease) Trace(root, turnId, outstanding, "codex-completion-missing");
                        yield return new HarnessToolResult(outstanding, UnconfirmedToolResult, true);
                    }
                    var error = unconfirmed || pending.Count > 0 ? UnconfirmedToolResult
                        : completed.String("status") == "completed" ? null : "The Codex turn did not complete. Check the selected model and provider.";
                    yield return new HarnessFinished(error, error is not null);
                    yield break;
            }
        }
    }

    private static void Trace(string root, string turnId, string callId, string stage)
    {
        try
        {
            var path = Path.Combine(root, "tool-delivery.log");
            var line = JsonSerializer.Serialize(new { time = DateTimeOffset.UtcNow, turnId, callId, stage });
            lock (traceLock)
            {
                if (new FileInfo(path) is { Exists: true, Length: > TurnTiming.MaxBytes })
                    File.Move(path, path + ".1", overwrite: true);
                File.AppendAllText(path, line + Environment.NewLine);
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
    }
}
