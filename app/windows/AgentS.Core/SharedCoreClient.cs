#nullable enable
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace AgentS.Core
{
    /// <summary>
    /// One long-lived <c>agents-core</c> process, spoken to with one JSON line per request. Every failure (missing
    /// binary, exit, timeout) answers null, so callers fall back instead of failing.
    /// </summary>
    public class SharedCoreClient : IDisposable
    {
        public static readonly TimeSpan Timeout = TimeSpan.FromSeconds(5);

        private Process? _process;
        private StreamWriter? _stdin;
        private StreamReader? _stdout;
        private readonly SemaphoreSlim _lock = new SemaphoreSlim(1, 1);

        public SharedCoreClient(string? coreBinaryPath = null)
        {
            var binaryPath = coreBinaryPath ?? Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "agents-core.exe");
            if (!File.Exists(binaryPath)) return;
            var psi = new ProcessStartInfo
            {
                FileName = binaryPath,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            try { _process = Process.Start(psi); }
            catch (Win32Exception) { _process = null; }
            if (_process == null) return;
            _stdin = _process.StandardInput;
            _stdout = _process.StandardOutput;
            // Drained so a chatty core can't fill the pipe and stall.
            _ = _process.StandardError.ReadToEndAsync();
        }

        public bool IsRunning => _process is { HasExited: false };

        public async Task<string?> SendRequestAsync(string action, object payload, CancellationToken cancellation = default)
        {
            if (!IsRunning || _stdin == null || _stdout == null) return null;

            await _lock.WaitAsync(cancellation);
            try
            {
                var json = JsonSerializer.Serialize(new { action, payload });
                await _stdin.WriteLineAsync(json.AsMemory(), cancellation);
                await _stdin.FlushAsync(cancellation);
                return await _stdout.ReadLineAsync(cancellation).AsTask().WaitAsync(Timeout, cancellation);
            }
            catch (Exception error) when (error is IOException or TimeoutException or ObjectDisposedException)
            {
                // The reply stream can no longer be trusted to match requests, so stop using this process.
                Stop();
                return null;
            }
            finally
            {
                _lock.Release();
            }
        }

        private void Stop()
        {
            try { if (_process is { HasExited: false }) _process.Kill(); }
            catch (InvalidOperationException) { }
            catch (Win32Exception) { }
        }

        public void Dispose()
        {
            try
            {
                _stdin?.Dispose();
                _stdout?.Dispose();
                Stop();
                _process?.Dispose();
            }
            catch { }
        }
    }
}
