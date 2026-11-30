using AgentS.Core;

/// <summary>Turn timing: milestones once each, one line per turn, a capped file.</summary>
internal static class TurnTimingTests
{
    public static void Run(Action<bool, string> check)
    {
        var timing = new TurnTiming();
        timing.Mark("prompt");
        foreach (var item in new HarnessEvent[] { new HarnessStarted("s1"), new HarnessToolCall("c1", "shell", "ls"), new HarnessTextDelta("m1", "Hi"),
                     new HarnessTextDelta("m1", " there"), new HarnessFinished(null, false) })
            timing.Observe(item);
        timing.Mark("prompt");
        var line = timing.Line("box Codex OpenRouter some/model");
        var stages = line.Split(' ').Skip(5).Select(part => part.Split('=')[0]).ToArray();
        check(stages is ["prompt", "session", "first-tool", "first-text", "finished", "total"] && line.Contains(" box Codex OpenRouter some/model ")
            && !line.Contains("Hi"), "A turn's line has its route and each milestone once, never the text");

        var folder = Directory.CreateTempSubdirectory("agent-s-timing").FullName;
        try
        {
            File.WriteAllText(Path.Combine(folder, TurnTiming.FileName), new string('x', (int)TurnTiming.MaxBytes + 1));
            timing.Save(folder, "this-pc ClaudeCode Ollama gemma4");
            var saved = File.ReadAllLines(Path.Combine(folder, TurnTiming.FileName));
            check(saved.Length == 1 && saved[0].Contains("this-pc ClaudeCode") && File.Exists(Path.Combine(folder, TurnTiming.FileName + ".1")),
                "The timing log rolls over past its cap");
            timing.Save(Path.Combine(folder, "missing", "folder"), "box");
            check(true, "Saving timing never throws");
        }
        finally { Directory.Delete(folder, recursive: true); }
    }
}
