using AgentS.Core;

/// <summary>The harness choices from the shared core, and the app's fallback copy of the same rule.</summary>
internal static class HarnessRulesTests
{
    public static async Task Run(Action<bool, string> check)
    {
        check(HarnessRules.Parse("""{"status":"Ok","data":{"harnesses":["claude-code","codex","deepseek","sai"],"sai_runtime":"sdk"}}""")
            is ["claude-code", "codex", "deepseek", "sai"], "A core reply lists the harnesses in order");
        check(new[] { null, "", "not json", "[]", """{"status":"Error","data":"bad"}""", """{"status":"Ok","data":{"harnesses":[]}}""",
                """{"status":"Ok","data":{"harnesses":["codex","codex"]}}""", """{"status":"Ok","data":{"harnesses":[1]}}""" }
            .All(reply => HarnessRules.Parse(reply) is null), "Errors and malformed core replies are rejected");

        check(HarnessRules.Fallback(ConversationTarget.Sai) is ["sai"], "A Sai computer runs only the Sai harness");
        check(Enum.GetValues<ConversationTarget>().All(t => HarnessRules.FallbackAutoApproves(t) == (t == ConversationTarget.Private)),
            "Only the Private computer auto approves by default; This PC, Box and Sai ask");
        var approving = System.Text.Json.JsonSerializer.Deserialize<Conversation>(System.Text.Json.JsonSerializer.Serialize(new Conversation { AutoApprove = true }))!;
        check(approving.AutoApprove == true && new Conversation().AutoApprove is null, "An agent's approval mode is saved; unset means the computer's default");
        check(new[] { ConversationTarget.Private, ConversationTarget.ThisPc }
            .All(t => HarnessRules.Fallback(t) is ["claude-code", "codex", "deepseek", "sai"]), "The sandbox and This PC offer all four harnesses");
        check(HarnessRules.Fallback(ConversationTarget.Box) is ["claude-code", "codex", "deepseek"], "Box offers every harness but Sai");
        check(HarnessRules.ToPrivate("claude-code") == PrivateHarness.ClaudeCode && HarnessRules.ToPrivate("codex") == PrivateHarness.Codex
            && HarnessRules.ToPrivate("deepseek") == PrivateHarness.DeepSeek && HarnessRules.ToPrivate("sai") is null && HarnessRules.ToPrivate("x") is null,
            "Shared names map to the app's harnesses");

        using (var missing = new SharedCoreClient(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".exe")))
            check(!missing.IsRunning && await missing.SendRequestAsync("HarnessChoices", new { computer = "box" }) is null
                && !await HarnessRules.Load(missing) && HarnessRules.Names(ConversationTarget.Box).SequenceEqual(HarnessRules.Fallback(ConversationTarget.Box)),
                "Without the core, the app keeps the fallback");

        // The real core, when it has been built (cargo build in app/shared).
        if (FindCore() is not { } core) { Console.WriteLine("SKIP: agents-core is not built"); return; }
        using var client = new SharedCoreClient(core);
        check(await HarnessRules.Load(client), "The core answers for every computer");
        check(Enum.GetValues<ConversationTarget>().All(t => HarnessRules.Names(t).SequenceEqual(HarnessRules.Fallback(t))),
            "The fallback matches the core's rule");
        check(Enum.GetValues<ConversationTarget>().All(t => HarnessRules.AutoApprovesByDefault(t) == HarnessRules.FallbackAutoApproves(t)),
            "The default approval modes match the core's");
    }

    internal static string? FindCore()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            foreach (var build in new[] { "release", "debug" })
                if (Path.Combine(dir.FullName, "shared", "target", build, "agents-core.exe") is var path && File.Exists(path)) return path;
        return null;
    }
}
