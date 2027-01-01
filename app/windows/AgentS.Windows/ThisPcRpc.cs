using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using AgentS.Core;

namespace AgentS.Windows;

/// <summary>One isolated harness process and its line-delimited JSON connection.</summary>
internal sealed class ThisPcRpc : IAsyncDisposable
{
    private readonly Process process;
    private readonly Task stderr, reading;
    private readonly Channel<JsonElement> events = Channel.CreateBounded<JsonElement>(4096);
    private readonly ConcurrentDictionary<int, TaskCompletionSource<JsonElement>> requests = new();
    private readonly SemaphoreSlim writes = new(1);
    private readonly CancellationTokenSource closing = new();
    private readonly string harness;
    private int nextId;

    public ThisPcRpc(ProcessStartInfo start, string harness)
    {
        this.harness = harness;
        process = Process.Start(start) ?? throw new PrivateComputerException($"Could not start {harness}.");
        stderr = process.StandardError.BaseStream.CopyToAsync(Stream.Null);
        reading = Pump(closing.Token);
    }

    public static ProcessStartInfo StartInfo(string executable, string workingDirectory, string home)
    {
        var start = new ProcessStartInfo(executable)
        {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true,
            RedirectStandardOutput = true, RedirectStandardError = true, WorkingDirectory = workingDirectory,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
        };
        start.Environment.Clear();
        foreach (var key in new[] { "SystemRoot", "WINDIR", "ComSpec", "PATHEXT" })
            if (Environment.GetEnvironmentVariable(key) is { } value) start.Environment[key] = value;
        foreach (var key in new[] { "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP" })
            start.Environment[key] = home;
        start.Environment["PATH"] = Path.GetDirectoryName(executable) + ";" + Environment.SystemDirectory;
        return start;
    }

    public async Task<JsonElement> Request(string method, object parameters, CancellationToken token) =>
        await Exchange(method, parameters, token) ?? throw new PrivateComputerException($"{harness} rejected {method}.");

    // A null reply is a confirmed rejection. A timeout or closed connection cannot confirm delivery.
    public async Task<JsonElement?> Exchange(string method, object parameters, CancellationToken token)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(45));
        var id = Interlocked.Increment(ref nextId);
        var answer = new TaskCompletionSource<JsonElement>(TaskCreationOptions.RunContinuationsAsynchronously);
        requests[id] = answer;
        try
        {
            if (reading.IsCompleted) throw Closed();
            await Write(new { jsonrpc = "2.0", id, method, @params = parameters }, timeout.Token);
            var message = await answer.Task.WaitAsync(timeout.Token);
            return message.Get("result") is { ValueKind: not JsonValueKind.Undefined } result ? result : null;
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested)
        {
            throw new PrivateComputerException($"{harness} did not respond to {method}.");
        }
        finally { requests.TryRemove(id, out _); }
    }

    private PrivateComputerException Closed() => new($"{harness} exited before the message finished.");

    public async Task<JsonElement> Next(CancellationToken token)
    {
        try { return await events.Reader.ReadAsync(token); }
        catch (ChannelClosedException) { throw Closed(); }
    }

    private async Task Pump(CancellationToken token)
    {
        try
        {
            while (await process.StandardOutput.ReadLineAsync(token) is { } line)
            {
                JsonElement message;
                try
                {
                    using var json = JsonDocument.Parse(line);
                    if (json.RootElement.ValueKind != JsonValueKind.Object) continue;
                    message = json.RootElement.Clone();
                }
                catch (JsonException) { continue; }
                if (message.Get("method").ValueKind == JsonValueKind.Undefined && message.Get("id").TryInt(out int id))
                {
                    if (requests.TryRemove(id, out var answer)) answer.TrySetResult(message);
                }
                else if (!events.Writer.TryWrite(message)) break;
            }
        }
        catch (Exception error) when (error is IOException or OperationCanceledException or ObjectDisposedException) { }
        finally
        {
            events.Writer.TryComplete();
            foreach (var request in requests.Values) request.TrySetException(Closed());
        }
    }

    public async Task Write(object value, CancellationToken token)
    {
        await writes.WaitAsync(token);
        try
        {
            await process.StandardInput.WriteLineAsync(JsonSerializer.Serialize(value).AsMemory(), token);
            await process.StandardInput.FlushAsync(token);
        }
        finally { writes.Release(); }
    }

    public async ValueTask DisposeAsync()
    {
        closing.Cancel();
        try { if (!process.HasExited) process.Kill(entireProcessTree: true); }
        catch (InvalidOperationException) { }
        try { await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(5)); }
        catch (TimeoutException) { }
        try { await stderr.WaitAsync(TimeSpan.FromSeconds(2)); }
        catch (Exception error) when (error is IOException or TimeoutException) { }
        await reading;
        closing.Dispose();
        process.Dispose();
    }
}
