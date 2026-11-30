using System.Diagnostics;
using System.Text.Json;

namespace AgentS.Core;

public enum SaiRuntimeState { Stopped, Starting, Ready, Disconnected, NeedsEnrollment, Failed }

/// <summary>
/// Supervises the bundled Sai runtime (sai-runtime run) as its contract asks: the enrollment code only in the
/// environment and only once, stdin kept open while it should run, a stop message then a kill after 10 s, and the
/// shared core (app/shared/src/sai_runtime.rs) reading its events and deciding what each exit means.
/// </summary>
public sealed class SaiRuntimeHost(string executable, SharedCoreClient? core, IReadOnlyList<string>? prefix = null, string? name = null) : IAsyncDisposable
{
    public const string CoreUnavailable = "Agent S could not reach its shared core, so it stopped the Sai runtime.";
    public static readonly TimeSpan StopGrace = TimeSpan.FromSeconds(10);

    private readonly object gate = new();
    private Process? process;
    private CancellationTokenSource? running;
    private Task? loop;

    public SaiRuntimeState State { get; private set; } = SaiRuntimeState.Stopped;
    public string? MachineId { get; private set; }
    /// <summary>A Sai run is using this computer's mouse and keyboard.</summary>
    public bool Busy { get; private set; }
    /// <summary>Why it stopped, when it wasn't asked to.</summary>
    public string? Message { get; private set; }
    public event Action? Changed;

    /// <summary>Starts the runtime unless it is running. <paramref name="enrollmentCode"/> enrolls this computer once.</summary>
    public void Start(string? enrollmentCode = null)
    {
        lock (gate)
        {
            if (loop is { IsCompleted: false }) return;
            running = new CancellationTokenSource();
            loop = Supervise(enrollmentCode, running.Token);
        }
    }

    public async Task StopAsync()
    {
        Task? current;
        lock (gate) { running?.Cancel(); current = loop; }
        if (current is not null) await current;
    }

    public async ValueTask DisposeAsync() => await StopAsync();

    private void Set(SaiRuntimeState state, string? message = null)
    {
        State = state; Message = message;
        if (state is not (SaiRuntimeState.Ready or SaiRuntimeState.Disconnected)) Busy = false;
        Changed?.Invoke();
    }

    private async Task Supervise(string? enrollmentCode, CancellationToken stop)
    {
        uint crashes = 0;
        while (!stop.IsCancellationRequested)
        {
            Set(SaiRuntimeState.Starting);
            int code; bool wasReady;
            try { (code, wasReady) = await RunOnce(enrollmentCode, stop); }
            catch (Exception error) when (error is System.ComponentModel.Win32Exception or InvalidOperationException)
            {
                Set(SaiRuntimeState.Failed, "Could not start the Sai runtime: " + error.Message);
                return;
            }
            enrollmentCode = null; // spent, or refused: never reused
            if (stop.IsCancellationRequested) break;
            if (wasReady) crashes = 0;
            var action = await Ask("SaiRuntimeExit", new { code, crashes });
            switch (action?.String("action"))
            {
                case "nothing": Set(SaiRuntimeState.Stopped); return;
                case "enroll": Set(SaiRuntimeState.NeedsEnrollment, "Connect this computer to Sai to use the Sai harness here."); return;
                case "stop": Set(SaiRuntimeState.Failed, action.Value.String("reason")); return;
                case "restart" when action.Value.Get("delay_ms") is { ValueKind: JsonValueKind.Number } wait && wait.TryGetInt64(out var delay):
                    if (delay > 0) crashes++;
                    try { await Task.Delay(TimeSpan.FromMilliseconds(delay), stop); } catch (OperationCanceledException) { }
                    break;
                default: Set(SaiRuntimeState.Failed, CoreUnavailable); return;
            }
        }
        Set(SaiRuntimeState.Stopped);
    }

    private async Task<(int Code, bool WasReady)> RunOnce(string? enrollmentCode, CancellationToken stop)
    {
        var start = new ProcessStartInfo(executable)
        {
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
        };
        foreach (var arg in prefix ?? []) start.ArgumentList.Add(arg);
        start.ArgumentList.Add("run");
        if (name is { Length: > 0 }) { start.ArgumentList.Add("--name"); start.ArgumentList.Add(name); }
        start.Environment.Remove("SAI_ENROLLMENT_TOKEN");
        if (enrollmentCode is not null) { start.ArgumentList.Add("--enroll"); start.Environment["SAI_ENROLLMENT_TOKEN"] = enrollmentCode; }

        using var child = Process.Start(start) ?? throw new InvalidOperationException("Could not start the Sai runtime.");
        lock (gate) process = child;
        _ = child.StandardError.ReadToEndAsync(CancellationToken.None); // its logs
        bool wasReady = false;
        using var stopping = stop.Register(() => _ = Stop(child));
        while (await child.StandardOutput.ReadLineAsync(CancellationToken.None) is { } line)
        {
            if (await Ask("SaiRuntimeEvent", new { line }) is not { } item) continue;
            switch (item.String("event"))
            {
                case "enrolled": MachineId = item.String("machine_id"); Changed?.Invoke(); break;
                case "ready": MachineId = item.String("machine_id"); wasReady = true; Set(SaiRuntimeState.Ready); break;
                case "disconnected": Set(SaiRuntimeState.Disconnected); break;
                case "busy": Busy = true; Changed?.Invoke(); break;
                case "idle": Busy = false; Changed?.Invoke(); break;
            }
        }
        await child.WaitForExitAsync(CancellationToken.None);
        lock (gate) process = null;
        return (child.ExitCode, wasReady);
    }

    /// <summary>The stop message, then closing stdin; a kill if it hasn't exited after <see cref="StopGrace"/>.</summary>
    private static async Task Stop(Process child)
    {
        try
        {
            await child.StandardInput.WriteLineAsync("""{"type":"stop"}""");
            await child.StandardInput.FlushAsync();
            child.StandardInput.Close();
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or ObjectDisposedException) { }
        try { await child.WaitForExitAsync().WaitAsync(StopGrace); }
        catch (TimeoutException) { try { child.Kill(entireProcessTree: true); } catch (InvalidOperationException) { } }
        catch (InvalidOperationException) { }
    }

    /// <summary>The core's data for a request, or null without the core.</summary>
    private async Task<JsonElement?> Ask(string action, object payload)
    {
        if (core is null || await core.SendRequestAsync(action, payload) is not { } reply) return null;
        try
        {
            using var document = JsonDocument.Parse(reply);
            return document.RootElement.String("status") == "Ok" ? document.RootElement.Get("data").Clone() : null;
        }
        catch (JsonException) { return null; }
    }
}
