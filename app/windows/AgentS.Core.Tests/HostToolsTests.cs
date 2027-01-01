using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using AgentS.Core;

/// <summary>Harness choices per computer, and Box's tools as Codex and DeepSeek get them (dynamic tools, MCP bridge).</summary>
internal static class HostToolsTests
{
    public static async Task Run(Action<bool, string> check)
    {
        PrivateHarness[] desktop = [PrivateHarness.ClaudeCode, PrivateHarness.Codex, PrivateHarness.DeepSeek];
        check(HarnessRules.Runnable(ConversationTarget.Box).SequenceEqual(desktop) && HarnessRules.Runnable(ConversationTarget.ThisPc).SequenceEqual(desktop)
            && HarnessRules.Runnable(ConversationTarget.Private).SequenceEqual(desktop) && HarnessRules.Runnable(ConversationTarget.Sai).Length == 0,
            "Box, This PC and Private offer Claude Code, Codex and DeepSeek; Sai waits for its SDK runner");
        var boxAgent = new Conversation { Target = ConversationTarget.Box, Harness = PrivateHarness.Codex, ModelId = "gemma4" };
        check(boxAgent.ThisPcHarness == PrivateHarness.Codex && boxAgent.Summary() == "Codex · gemma4", "A Box agent keeps and shows its harness");
        check(new Conversation { Target = ConversationTarget.Box }.ThisPcHarness == PrivateHarness.ClaudeCode, "Existing Box agents stay on Claude Code");
        foreach (var account in new[] { ModelProvider.ClaudeAccount, ModelProvider.CodexAccount })
        {
            var boxAccount = new Conversation { Target = ConversationTarget.Box, Provider = account };
            check(boxAccount.ThisPcHarness == account.AccountHarness()
                  && ModelProviders.Choices(account.AccountHarness()).Contains(account),
                $"Box offers and runs the {account.AccountName()} like This PC");
        }

        using (var mixed = JsonDocument.Parse("""{"content":[{"type":"text","text":"ok"},{"type":"image","mimeType":"image/png","data":"AQID"},{"type":"image","mimeType":"image/bmp","data":"AQID"}]}"""))
        {
            var output = BoxHostTools.Output(mixed.RootElement);
            check(output.Success && output.Text == "ok" && output.Images is [{ MimeType: "image/png", Base64: "AQID" }], "Box results keep text and supported images");
        }
        using (var failed = JsonDocument.Parse("""{"isError":true,"content":[{"type":"text","text":"no such box"}]}"""))
            check(BoxHostTools.Output(failed.RootElement) is { Success: false, Text: "no such box" }, "A Box tool error stays an error");
        using (var structured = JsonDocument.Parse("""{"content":[],"structuredContent":{"state":"running"}}"""))
            check(BoxHostTools.Output(structured.RootElement).Text == """{"state":"running"}""", "Structured content is used when there's no text");

        if (HarnessRulesTests.FindCore() is not { } path) { Console.WriteLine("SKIP: agents-core is not built"); return; }
        using var core = new SharedCoreClient(path);
        var box = new BoxTests.FakeBox();
        using var client = new BoxClient("key", box);
        var tools = new BoxHostTools(await BoxAgentTools.Load(client, core, "work"), "work");
        check(tools.Definitions.Select(d => d.Name).ToArray() is ["shell"] && tools.Instructions.Contains("the box named \"work\"")
            && tools.Instructions.Contains("provided by Agent S") && !tools.Instructions.Contains("mcp__box__"), "Box tools and instructions for an app-routed harness");
        using var ls = JsonDocument.Parse("""{"command":"ls -la"}""");
        check(tools.Describe("c1", "shell", ls.RootElement) is { Id: "c1", Name: "shell", Summary: "ls -la" } && tools.Describe("c2", "box_delete", ls.RootElement) is null,
            "Calls are shown by tool and summary; blocked tools are refused");
        check((await tools.Run("shell", ls.RootElement, default)).Success && box.LastArguments?.GetProperty("box").GetString() == "work", "Box tool calls run on the agent's box");

        using var turn = new CancellationTokenSource();
        using var bridge = new HostToolsBridge(tools, turn.Token);
        bridge.Start();
        using var http = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { Timeout = TimeSpan.FromSeconds(5) };
        async Task<string> Post(string body)
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{bridge.Port}/mcp") { Content = new StringContent(body, Encoding.UTF8, "application/json") };
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bridge.Token);
            using var response = await http.SendAsync(request);
            return await response.Content.ReadAsStringAsync();
        }
        var listed = await Post("""{"jsonrpc":"2.0","id":1,"method":"tools/list"}""");
        check(listed.Contains("\"name\":\"shell\"") && !listed.Contains("box_delete") && !listed.Contains("\"box\""), "DeepSeek's bridge lists only the scoped Box tools");
        const string call = """{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"shell","arguments":{"command":"pwd","box":"other"}}}""";
        check((await Post(call)).Contains("\"isError\":true") && box.LastArguments?.GetProperty("command").GetString() == "ls -la", "The bridge refuses Box calls outside a turn");
        bridge.CanRun = true;
        var ran = await Post(call);
        check(ran.Contains("\"isError\":false") && box.LastArguments?.GetProperty("command").GetString() == "pwd"
            && box.LastArguments?.GetProperty("box").GetString() == "work", "The bridge runs Box calls on the agent's box during a turn");
    }
}
