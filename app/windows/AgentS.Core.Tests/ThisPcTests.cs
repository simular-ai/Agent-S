using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using AgentS.Core;

/// <summary>This PC agents (approvals, Claude Code arguments) and the OpenRouter proxy, against loopback fixtures.</summary>
internal static class ThisPcTests
{
    private const string Pc = "C:/Users/me/AppData/Local/Simular/agent-s-tools/pc";

    public static async Task Run(Action<bool, string> check)
    {
        // ---- Saved agents ----
        var older = JsonSerializer.Deserialize<Conversation>("""{"Name":"Private agent","Target":"Private"}""")!;
        check(older.Provider == ModelProvider.Ollama, "Existing agents default to Ollama");
        var saved = JsonSerializer.Serialize(new Conversation { Target = ConversationTarget.ThisPc, Provider = ModelProvider.OpenRouter, ModelId = "anthropic/claude-sonnet-5.5" });
        var restored = JsonSerializer.Deserialize<Conversation>(saved)!;
        check(saved.Contains("\"ThisPc\"") && saved.Contains("\"OpenRouter\"") && restored.Target == ConversationTarget.ThisPc && restored.Provider == ModelProvider.OpenRouter,
            "This PC target and provider are saved by name");
        check(!JsonSerializer.Serialize(new ChatEntry { Text = "x", LocalAnswer = _ => { } }).Contains("LocalAnswer"), "Pending approvals are never saved to history");

        var sourceAgent = new Conversation
        {
            Name = "Editor", Target = ConversationTarget.Box, ComputerId = "computer", ModelId = "gemma4",
            Harness = PrivateHarness.Codex, Provider = ModelProvider.OpenRouter, AutoApprove = true,
            BoxName = "work", Color = "Blue", SessionId = "session",
            Entries = [new ChatEntry { Role = "You", Text = "old" }],
        };
        sourceAgent.HarnessSessions[PrivateHarness.Codex] = "codex-session";
        sourceAgent.AccountSessions[ModelProvider.OpenRouter] = "account-session";
        sourceAgent.PrivateAttachmentPaths.Add("C:/copy.txt");
        var clone = sourceAgent.Clone("Editor copy");
        check(clone.Id != sourceAgent.Id && clone.Name == "Editor copy" && clone.Target == ConversationTarget.Box &&
              clone.ComputerId == "computer" && clone.ModelId == "gemma4" && clone.Harness == PrivateHarness.Codex &&
              clone.Provider == ModelProvider.OpenRouter && clone.AutoApprove == true && clone.BoxName == "work" &&
              clone.Color == "Blue" && clone.SessionId is null && clone.Entries.Count == 0 &&
              clone.HarnessSessions.Count == 0 && clone.AccountSessions.Count == 0 && clone.PrivateAttachmentPaths.Count == 0,
            "A cloned agent keeps its route and settings but starts a fresh conversation");

        check(restored.ThisPcHarness == PrivateHarness.ClaudeCode, "Older This PC agents keep Claude Code");
        foreach (var harness in new[] { PrivateHarness.Codex, PrivateHarness.DeepSeek })
        {
            restored.Harness = harness;
            restored.HarnessSessions[harness] = "fixture-session";
            var loaded = JsonSerializer.Deserialize<Conversation>(JsonSerializer.Serialize(restored))!;
            check(loaded.ThisPcHarness == harness && loaded.HarnessSessions[harness] == "fixture-session",
                $"This PC persists its selected {harness} harness and session");
        }
        foreach (var provider in new[] { ModelProvider.ClaudeAccount, ModelProvider.CodexAccount })
        {
            var agent = new Conversation { Target = ConversationTarget.ThisPc, Provider = provider };
            var harness = provider.AccountHarness()!.Value;
            agent.HarnessSessions[harness] = "proxy-session";
            check(agent.ThisPcHarness == harness && agent.HarnessSession(harness) is null,
                $"{provider} selects its harness and starts outside the proxy session");
            agent.SetHarnessSession(harness, "account-session");
            var loaded = JsonSerializer.Deserialize<Conversation>(JsonSerializer.Serialize(agent))!;
            check(loaded.Provider == provider && loaded.HarnessSession(harness) == "account-session",
                $"{provider} and its session survive reloading the conversation");
            loaded.SetHarnessSession(harness, null);
            check(loaded.HarnessSession(harness) is null && loaded.HarnessSessions[harness] == "proxy-session",
                $"Clearing the {provider} session preserves the proxy session");
        }

        // ---- Activity and approval descriptions ----
        JsonElement Input(string json) { using var d = JsonDocument.Parse(json); return d.RootElement.Clone(); }
        JsonElement Bash(string command) => Input(JsonSerializer.Serialize(new { command }));
        foreach (var ui in new[] { $"{Pc} click 3", $"{Pc} open notepad", $"{Pc} type 2 hi", $"{Pc} key ctrl+l", $"{Pc} tree", $"{Pc} screenshot", $"{Pc} focus Notepad" })
            check(ThisPcAgent.IsUICommand("Bash", Bash(ui), Pc), "Works in the PC's apps (shows Agent Activity): " + ui[(Pc.Length + 1)..]);
        foreach (var other in new[] { "ls", "git status", $"/other/pc click 3" })
            check(!ThisPcAgent.IsUICommand("Bash", Bash(other), Pc), "Not app work: " + other);
        check(!ThisPcAgent.IsUICommand("Write", Input("""{"file_path":"C:/x.txt","content":"x"}"""), Pc), "Writing a file isn't app work");
        const string spaced = "C:/Users/My Name/AppData/Local/Simular/agent-s-tools/pc";
        check(ThisPcAgent.IsUICommand("Bash", Bash($"\"{spaced}\" tree"), spaced)
            && ThisPcAgent.Instructions(spaced).Contains($"\\\"{spaced}\\\" tree"),
            "A tool path with spaces is quoted in the instructions and still recognized");
        check(ThisPcAgent.Describe("Bash", Bash("del C:\\x")) == "Run: del C:\\x" &&
              ThisPcAgent.Describe("Edit", Input("""{"file_path":"a.txt","old_string":"x","new_string":"y"}""")).Contains("replace “x” with “y”"),
            "Approvals show the exact command or change");

        // ---- Claude Code arguments ----
        var mcpConfig = ThisPcAgent.McpConfig(1234);
        var args = ThisPcAgent.ClaudeArguments("--help", null, Pc, mcpConfig);
        check(args[0] == "-p" && args[^2] == "--" && args[^1] == "--help" &&
              args.Contains("dontAsk") && !args.Contains("bypassPermissions") && !args.Contains("--settings") &&
              args.Contains("--strict-mcp-config") && args[args.IndexOf("--mcp-config") + 1] == mcpConfig &&
              args[args.IndexOf("--setting-sources") + 1] == "" && args[args.IndexOf("--tools") + 1] == "" &&
              args[args.IndexOf("--allowedTools") + 1] == ThisPcAgent.ClaudeCommandTool && !args.Contains("--resume"),
            "Claude Code can only use the app-owned command tool");
        check(ThisPcAgent.ClaudeArguments("x", "s-1", Pc, mcpConfig) is var resumed &&
            resumed[resumed.IndexOf("--resume") + 1] == "s-1", "This PC sessions resume");
        var accountArgs = ThisPcAgent.ClaudeArguments("--help", null, Pc, mcpConfig, usesAccount: true);
        var settingsAt = accountArgs.IndexOf("--settings");
        using (var settings = JsonDocument.Parse(accountArgs[settingsAt + 1]))
        {
            accountArgs.RemoveRange(settingsAt, 2);
            check(accountArgs.SequenceEqual(args) && settings.RootElement.GetProperty("disableClaudeAiConnectors").GetBoolean()
                && !settings.RootElement.GetProperty("syncClaudeAiPlugins").GetBoolean()
                && !settings.RootElement.GetProperty("syncClaudeAiSkills").GetBoolean(),
                "Claude account turns keep the command approval configuration and disable account integrations");
        }
        const string init = """{"type":"system","subtype":"init","session_id":"turn-1","tools":["mcp__agent_s__pc_command","EndConversation"],"mcp_servers":[{"name":"agent_s","status":"connected"}]}""";
        check(!ThisPcAgent.HasUnexpectedClaudeTools(init), "The real startup event shape accepts the configured tools");
        foreach (var unexpected in new[] { "Bash", "Write", "mcp__other__command" })
            check(ThisPcAgent.HasUnexpectedClaudeTools(init.Replace("EndConversation", unexpected)),
                $"Startup detects an unexpected {unexpected} tool");
        check(!ThisPcAgent.HasUnexpectedClaudeTools("""{"type":"assistant","tools":["Bash"]}"""),
            "The startup guard ignores non-init stream events");
        using (var config = JsonDocument.Parse(mcpConfig))
        {
            var server = config.RootElement.GetProperty("mcpServers").GetProperty("agent_s");
            check(server.GetProperty("type").GetString() == "http" &&
                server.GetProperty("url").GetString() == "http://127.0.0.1:1234/mcp" &&
                server.GetProperty("headers").GetProperty("Authorization").GetString() == "Bearer ${AGENT_S_PC_TOKEN}",
                "The inline config scopes the command tool to the authenticated loopback bridge");
        }
        var env = ThisPcAgent.ModelEnvironment(ModelProvider.OpenRouter, "http://127.0.0.1:5", "agent-s-token", "anthropic/claude-sonnet-5.5");
        check(env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:5" && env["ANTHROPIC_AUTH_TOKEN"] == "agent-s-token" && env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "200000",
            "OpenRouter turns use the proxy and its token, never the key");
        check(ThisPcAgent.ModelEnvironment(ModelProvider.Ollama, HarnessCommand.OllamaUrl, "ollama", "m")["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768",
            "Ollama turns keep a local model's window");

        // ---- This PC command bridge ----
        var requestedCommands = new List<string>();
        using var turn = new CancellationTokenSource();
        using var bridge = new ThisPcMcpBridge((command, _) =>
        {
            requestedCommands.Add(command);
            return Task.FromResult(command == "pc apps"
                ? new ThisPcCommandResult("Fixture output", true)
                : new ThisPcCommandResult("Denied by the approval callback", false));
        }, turn.Token);
        bridge.Start();
        using var bridgeClient = new HttpClient(new SocketsHttpHandler { UseProxy = false })
        { Timeout = TimeSpan.FromSeconds(5) };
        async Task<(HttpStatusCode Status, string Body)> SubmitCommand(string? token, string body)
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{bridge.Port}/mcp")
            { Content = new StringContent(body, Encoding.UTF8, "application/json") };
            if (token is not null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            using var response = await bridgeClient.SendAsync(request);
            return (response.StatusCode, await response.Content.ReadAsStringAsync());
        }

        const string call = """{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"pc_command","arguments":{"command":"pc apps"}}}""";
        foreach (var invalidToken in new[] { null, "invalid" })
            check((await SubmitCommand(invalidToken, call)).Status == HttpStatusCode.Forbidden,
                "The command bridge refuses requests without the turn's token");
        check((await SubmitCommand(bridge.Token, "not json")).Status == HttpStatusCode.BadRequest,
            "The command bridge rejects malformed JSON");
        var unavailable = await SubmitCommand(bridge.Token, call);
        check(unavailable.Status == HttpStatusCode.OK && unavailable.Body.Contains("\"isError\":true") &&
            requestedCommands.Count == 0, "Rejected and inactive requests never reach the command callback");
        bridge.CanRun = true;
        var denied = await SubmitCommand(bridge.Token, call.Replace("pc apps", "pc tree"));
        check(denied.Status == HttpStatusCode.OK && denied.Body.Contains("\"isError\":true") &&
            denied.Body.Contains("Denied by the approval callback"), "The bridge preserves the approval callback's denial");
        var allowed = await SubmitCommand(bridge.Token, call);
        check(allowed.Status == HttpStatusCode.OK && allowed.Body.Contains("\"isError\":false") &&
            allowed.Body.Contains("Fixture output") && requestedCommands.SequenceEqual(new[] { "pc tree", "pc apps" }),
            "The bridge forwards the exact requested command and returns the allowed result");
        turn.Cancel();
        var stopped = await SubmitCommand(bridge.Token, call);
        check(stopped.Status == HttpStatusCode.OK && stopped.Body.Contains("\"isError\":true") &&
            requestedCommands.Count == 2, "A canceled turn can no longer run commands");

        // ---- OpenRouter proxy ----
        var upstream = new FakeOpenRouter();
        string? key = "sk-or-secret";
        bool zdr = false;
        using var proxy = new OpenRouterProxy(() => key, upstream, () => zdr);
        proxy.Start();
        using var client = new HttpClient(new SocketsHttpHandler { UseProxy = false });
        async Task<HttpResponseMessage> Call(string path, string? token, bool apiKeyHeader = false)
        {
            var request = new HttpRequestMessage(HttpMethod.Post, proxy.BaseUrl + path) { Content = new StringContent("""{"model":"m","stream":true}""", Encoding.UTF8, "application/json") };
            if (token is not null)
            {
                if (apiKeyHeader) request.Headers.Add("x-api-key", token);
                else request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            }
            return await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        }
        using (var response = await Call("/v1/messages", proxy.Token, apiKeyHeader: true))
        {
            var text = await response.Content.ReadAsStringAsync();
            check(response.StatusCode == HttpStatusCode.OK && text == "event: one\n\nevent: two\n\n" && upstream.Url == "https://openrouter.ai/api/v1/messages",
                "The proxy forwards /v1 requests to OpenRouter and streams the answer back");
            check(upstream.Auth == "Bearer sk-or-secret" && upstream.ApiKey is null && upstream.Body == """{"model":"m","stream":true}""",
                "The proxy swaps the agent's token for the saved key");
        }
        zdr = true;
        using (var response = await Call("/v1/messages", proxy.Token))
        {
            using var sent = JsonDocument.Parse(upstream.Body!);
            check(response.StatusCode == HttpStatusCode.OK && sent.RootElement.GetProperty("provider").GetProperty("zdr").GetBoolean()
                  && sent.RootElement.GetProperty("model").GetString() == "m", "With ZDR required, inference requests ask OpenRouter for ZDR endpoints");
        }
        upstream.Url = null;
        using (var response = await Call("/v1/keys", proxy.Token))
            check(response.StatusCode == HttpStatusCode.Forbidden && upstream.Url is null, "With ZDR required, non-inference routes are refused");
        zdr = false;
        upstream.Url = null;
        using (var response = await Call("/v1/messages", "guess")) check(response.StatusCode == HttpStatusCode.Forbidden && upstream.Url is null, "Without the proxy token nothing reaches OpenRouter");
        // Raw requests: HttpClient would tidy these paths before sending them.
        async Task<string> Raw(string path)
        {
            using var tcp = new TcpClient();
            await tcp.ConnectAsync(IPAddress.Loopback, proxy.Port);
            var stream = tcp.GetStream();
            await stream.WriteAsync(Encoding.ASCII.GetBytes($"GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {proxy.Token}\r\nContent-Length: 0\r\n\r\n"));
            return (await new StreamReader(stream).ReadLineAsync()) ?? "";
        }
        check((await Raw("/v1/../keys")).Contains(" 404 ") && upstream.Url is null, "Only OpenRouter's /v1 API is reachable");
        check((await Raw("/v1/%2e%2e/keys")).Contains(" 404 ") && (await Raw("/api/keys")).Contains(" 404 ") && upstream.Url is null, "Encoded and other paths are refused");
        key = null;
        using (var response = await Call("/v1/messages", proxy.Token))
            check(response.StatusCode == HttpStatusCode.Unauthorized && (await response.Content.ReadAsStringAsync()).Contains("Accounts"), "A missing key is reported, not sent");
    }

    private sealed class FakeOpenRouter : HttpMessageHandler
    {
        public string? Url, Auth, ApiKey, Body;
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Url = request.RequestUri!.AbsoluteUri;
            Auth = request.Headers.Authorization?.ToString();
            ApiKey = request.Headers.TryGetValues("x-api-key", out var values) ? values.First() : null;
            Body = request.Content is null ? null : await request.Content.ReadAsStringAsync(cancellationToken);
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("event: one\n\nevent: two\n\n", Encoding.UTF8, "text/event-stream") };
        }
    }
}
