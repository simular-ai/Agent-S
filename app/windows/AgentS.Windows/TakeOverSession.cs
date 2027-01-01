using System.Diagnostics;
using System.Text;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>
/// A take-over of the WSL Private computer: one wsl.exe sends the person's input to the guest's xdotool
/// loop, another streams the display back as PNG frames. Disposing ends both.
/// </summary>
internal sealed class TakeOverSession : IDisposable
{
    private static string WslExe => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "wsl.exe");
    private readonly Process input, frames;
    private readonly SemaphoreSlim writeGate = new(1, 1);
    private readonly CancellationTokenSource stop = new();

    /// <summary>Called off the UI thread with each new frame.</summary>
    public event Action<byte[]>? Frame;
    public bool IsAlive => !input.HasExited && !frames.HasExited;

    public TakeOverSession()
    {
        input = Start(TakeOverInput.GuestLoop, takeOver: true);
        frames = Start(TakeOverInput.FrameLoop);
        _ = input.StandardError.BaseStream.CopyToAsync(Stream.Null);
        _ = frames.StandardError.BaseStream.CopyToAsync(Stream.Null);
        _ = Task.Run(ReadFrames);
    }

    public async Task<bool> WaitUntilReady() =>
        await input.StandardOutput.ReadLineAsync(stop.Token).AsTask().WaitAsync(TimeSpan.FromSeconds(5)) == "ready";

    private static Process Start(string script, bool takeOver = false)
    {
        var start = new ProcessStartInfo(WslExe)
        {
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.ASCII, StandardInputEncoding = new UTF8Encoding(false),
        };
        const string acquire = """
            set -e
            state="$HOME/.local/state/agent-s/desktop"
            mkdir -p "$state"
            exec flock --close -w 2 "$state/lock" /bin/bash -c 'set -e; : > "$1/reservation"; printf "ready\n"; exec /bin/bash -c "$2"' _ "$state" "$1"
            """;
        string command = script.Replace("\r\n", "\n");
        string[] args = takeOver
            ? ["/bin/bash", "-c", acquire.Replace("\r\n", "\n"), "_", command]
            : ["/bin/bash", "-c", command];
        foreach (var argument in WslComputer.AsAgent(args))
            start.ArgumentList.Add(argument);
        return Process.Start(start) ?? throw new PrivateComputerException("Could not reach the Private computer in WSL.");
    }

    private async Task ReadFrames()
    {
        try
        {
            while (!stop.IsCancellationRequested && await frames.StandardOutput.ReadLineAsync(stop.Token) is { } line)
            {
                if (line.Length == 0) continue;
                try { Frame?.Invoke(Convert.FromBase64String(line)); } catch (FormatException) { }
            }
        }
        catch (Exception error) when (error is OperationCanceledException or IOException or ObjectDisposedException) { }
    }

    /// <summary>Sends one line from <see cref="TakeOverInput"/>; inputs arrive in order.</summary>
    public Task Send(string? line) => line is null ? Task.CompletedTask : Send(() => Task.FromResult<string?>(line));

    /// <summary>Prepares clipboard input and handles any reply in order with other guest input.</summary>
    public async Task Send(Func<Task<string?>> prepare, Action<string>? onCopy = null)
    {
        if (stop.IsCancellationRequested) return;
        await writeGate.WaitAsync();
        try
        {
            if (stop.IsCancellationRequested || input.HasExited) return;
            var line = await prepare();
            if (line is null || stop.IsCancellationRequested) return;
            await input.StandardInput.WriteAsync(line.AsMemory(), stop.Token);
            await input.StandardInput.WriteAsync("\n".AsMemory(), stop.Token);
            await input.StandardInput.FlushAsync(stop.Token);
            if (onCopy is not null &&
                TakeOverInput.ReadClipboard(await input.StandardOutput.ReadLineAsync(stop.Token)) is { } text &&
                !stop.IsCancellationRequested)
                onCopy(text);
        }
        catch (Exception error) when (error is IOException or OperationCanceledException or InvalidOperationException) { }
        finally { writeGate.Release(); }
    }

    public void Dispose()
    {
        stop.Cancel();
        foreach (var process in new[] { input, frames })
        {
            try { if (!process.HasExited) process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            process.Dispose();
        }
    }
}
