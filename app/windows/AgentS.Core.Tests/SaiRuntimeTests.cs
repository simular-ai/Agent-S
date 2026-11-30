using AgentS.Core;

/// <summary>A stand-in for sai-runtime (this test program with "fake-sai-runtime"), following its contract.</summary>
internal static class FakeSaiRuntime
{
    public static int Run(string scenario, string[] args)
    {
        var code = Environment.GetEnvironmentVariable("SAI_ENROLLMENT_TOKEN");
        switch (scenario)
        {
            case "revoked":
                return 11;
            case "enroll" when !args.Contains("--enroll") || code != "code-1" || args.Contains("code-1"):
                return 10;
            case "enroll":
                Console.WriteLine("""{"type":"enrolled","machineId":"tm_test"}""");
                Console.WriteLine("""{"type":"ready","machineId":"tm_test"}""");
                Console.WriteLine("""{"type":"something_new"}""");
                Console.WriteLine("""{"type":"busy"}""");
                Console.WriteLine("""{"type":"idle"}""");
                while (Console.ReadLine() is { } line)
                    if (line.Contains("\"stop\"")) return 0;
                return 0;
            default:
                return 2;
        }
    }
}

/// <summary>Supervising the Sai runtime against <see cref="FakeSaiRuntime"/>.</summary>
internal static class SaiRuntimeTests
{
    public static async Task Run(Action<bool, string> check)
    {
        var self = Environment.ProcessPath!;
        await using (var orphan = new SaiRuntimeHost(self, null, ["fake-sai-runtime", "revoked"]))
        {
            orphan.Start();
            check(await Until(() => orphan.State == SaiRuntimeState.Failed) && orphan.Message == SaiRuntimeHost.CoreUnavailable,
                "Without the core, the Sai runtime is stopped rather than guessed at");
        }
        await using (var missing = new SaiRuntimeHost(Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".exe"), null))
        {
            missing.Start();
            check(await Until(() => missing.State == SaiRuntimeState.Failed) && missing.Message!.StartsWith("Could not start"), "A missing runtime is reported");
        }

        if (HarnessRulesTests.FindCore() is not { } path) { Console.WriteLine("SKIP: agents-core is not built"); return; }
        using var core = new SharedCoreClient(path);

        await using (var host = new SaiRuntimeHost(self, core, ["fake-sai-runtime", "enroll"], "Agent S test"))
        {
            host.Start("code-1");
            check(await Until(() => host.State == SaiRuntimeState.Ready) && host.MachineId == "tm_test",
                "The runtime enrolls with a code from the environment and reports its machine");
            check(await Until(() => !host.Busy), "Busy and idle are tracked; unknown events are ignored");
            await host.StopAsync();
            check(host.State == SaiRuntimeState.Stopped, "Stopping sends the stop message and the runtime exits");
        }
        await using (var host = new SaiRuntimeHost(self, core, ["fake-sai-runtime", "enroll"]))
        {
            host.Start();
            check(await Until(() => host.State == SaiRuntimeState.NeedsEnrollment), "Without a credential or code, it asks to be connected");
        }
        await using (var host = new SaiRuntimeHost(self, core, ["fake-sai-runtime", "revoked"]))
        {
            host.Start();
            check(await Until(() => host.State == SaiRuntimeState.Failed) && host.Message!.Contains("removed"), "A revoked machine stops with a reason");
        }
    }

    private static async Task<bool> Until(Func<bool> condition)
    {
        for (var waited = 0; waited < 15_000; waited += 50)
        {
            if (condition()) return true;
            await Task.Delay(50);
        }
        return condition();
    }
}
