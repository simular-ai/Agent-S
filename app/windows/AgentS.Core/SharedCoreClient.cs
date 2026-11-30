#nullable enable
using System;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

namespace AgentS.Core
{
    public class SharedCoreClient : IDisposable
    {
        private Process? _process;
        private StreamWriter? _stdin;
        private StreamReader? _stdout;
        private readonly SemaphoreSlim _lock = new SemaphoreSlim(1, 1);

        public SharedCoreClient(string? coreBinaryPath = null)
        {
            var binaryPath = coreBinaryPath ?? Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "agents-core.exe");
            if (File.Exists(binaryPath))
            {
                var psi = new ProcessStartInfo
                {
                    FileName = binaryPath,
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                _process = Process.Start(psi);
                if (_process != null)
                {
                    _stdin = _process.StandardInput;
                    _stdout = _process.StandardOutput;
                }
            }
        }

        public async Task<string?> SendRequestAsync(string action, object payload)
        {
            if (_process == null || _process.HasExited || _stdin == null || _stdout == null)
            {
                return null;
            }

            await _lock.WaitAsync();
            try
            {
                var req = new { action, payload };
                var json = JsonSerializer.Serialize(req);
                await _stdin.WriteLineAsync(json);
                await _stdin.FlushAsync();
                return await _stdout.ReadLineAsync();
            }
            finally
            {
                _lock.Release();
            }
        }

        public void Dispose()
        {
            try
            {
                _stdin?.Dispose();
                _stdout?.Dispose();
                if (_process != null && !_process.HasExited)
                {
                    _process.Kill();
                }
                _process?.Dispose();
            }
            catch { }
        }
    }
}
