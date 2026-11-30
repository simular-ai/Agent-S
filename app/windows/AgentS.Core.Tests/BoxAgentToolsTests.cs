using System.Text.Json;
using AgentS.Core;

/// <summary>Box tools routed by the app (Codex, DeepSeek): chosen and scoped by the shared core, against a fake Box.</summary>
internal static class BoxAgentToolsTests
{
    public static async Task Run(Action<bool, string> check)
    {
        var box = new BoxTests.FakeBox();
        try { await BoxAgentTools.Load(new BoxClient("key", box), null, null); check(false, "Without the core, Box tools are refused"); }
        catch (BoxException error) { check(error.Message == BoxAgentTools.CoreUnavailable && box.Methods.Count == 0, "Without the core, Box tools are refused"); }

        if (HarnessRulesTests.FindCore() is not { } path) { Console.WriteLine("SKIP: agents-core is not built"); return; }
        using var core = new SharedCoreClient(path);
        using var client = new BoxClient("key", box);

        var tools = await BoxAgentTools.Load(client, core, null);
        var names = tools.Definitions.Select(t => t.GetProperty("name").GetString()).ToArray();
        check(names is ["shell", "screenshot"] && box.Methods.Count(m => m == "tools/list") == 2,
            "Every page of Box's tools is read and account tools are dropped");
        check(!tools.Definitions[0].GetProperty("inputSchema").GetProperty("properties").TryGetProperty("box", out _),
            "The harness never sees the box selector");

        using var asked = JsonDocument.Parse("""{"command":"ls","box":"someone-else"}""");
        var result = await tools.Call("shell", asked.RootElement);
        check(box.LastArguments?.GetRawText() == """{"command":"ls"}""" && result.ValueKind == JsonValueKind.Object,
            "The default box ignores a box chosen by the model");

        var named = await BoxAgentTools.Load(client, core, "work");
        check(named.Definitions.Select(t => t.GetProperty("name").GetString()).ToArray() is ["shell"] && !named.Has("screenshot"),
            "A named box keeps only tools that can be pointed at it");
        await named.Call("shell", asked.RootElement);
        check(box.LastArguments?.GetProperty("box").GetString() == "work", "Calls go to the agent's box");

        try { await tools.Call("box_delete", asked.RootElement); check(false, "Unlisted tools are refused"); }
        catch (BoxException) { check(box.LastArguments?.GetProperty("command").GetString() == "ls", "Unlisted tools are refused"); }

        box.ToolError = true;
        var failed = await tools.Call("screenshot", default);
        check(failed.TryGetProperty("isError", out var isError) && isError.GetBoolean(), "A Box tool error is returned to the harness");
        box.ToolError = false;
    }
}
