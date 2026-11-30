using System.Diagnostics;

namespace AgentS.Core;

/// <summary>
/// When a turn's milestones happen, to find where the time to the first response goes: "prompt" (the app's own
/// setup), "session" (the harness started: process, model setup, Box tools), "first tool", "first text", "finished".
/// One line per turn in timing.log; no prompt text and no keys.
/// </summary>
public sealed class TurnTiming
{
    public const string FileName = "timing.log";
    public const long MaxBytes = 256 * 1024;

    private readonly Stopwatch clock = Stopwatch.StartNew();
    private readonly List<(string Stage, long Ms)> marks = [];

    /// <summary>Records the first time <paramref name="stage"/> happens.</summary>
    public void Mark(string stage)
    {
        lock (marks) if (!marks.Any(m => m.Stage == stage)) marks.Add((stage, clock.ElapsedMilliseconds));
    }

    public void Observe(HarnessEvent item)
    {
        if (item switch
            {
                HarnessStarted => "session",
                HarnessToolCall => "first tool",
                HarnessText or HarnessTextDelta or HarnessTextSnapshot => "first text",
                HarnessFinished => "finished",
                _ => null,
            } is { } stage) Mark(stage);
    }

    public string Line(string route)
    {
        lock (marks)
            return $"{DateTime.Now:yyyy-MM-ddTHH:mm:ss} {route} " + string.Join(" ", marks.Select(m => $"{m.Stage.Replace(' ', '-')}={m.Ms}ms"))
                + $" total={clock.ElapsedMilliseconds}ms";
    }

    /// <summary>Appends this turn's line; keeps the previous file as timing.log.1 past <see cref="MaxBytes"/>. Never throws.</summary>
    public void Save(string folder, string route)
    {
        try
        {
            var path = Path.Combine(folder, FileName);
            if (new FileInfo(path) is { Exists: true, Length: > MaxBytes }) File.Move(path, path + ".1", overwrite: true);
            File.AppendAllText(path, Line(route) + Environment.NewLine);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
    }
}
