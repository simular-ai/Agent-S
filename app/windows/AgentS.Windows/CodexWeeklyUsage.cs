using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using AgentS.Core;

namespace AgentS.Windows;

internal static class CodexWeeklyUsage
{
    public static async Task<SubscriptionWeeklyUsage?> Read(ConversationTarget target)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        var token = timeout.Token;
        try
        {
            ProcessStartInfo start;
            if (target == ConversationTarget.Private)
            {
                if (!await WslComputer.SandboxFilesAvailable(token))
                    throw new PrivateComputerException("Turn on the Private computer to check its Codex usage.");
                start = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "wsl.exe"))
                {
                    CreateNoWindow = true, UseShellExecute = false, RedirectStandardInput = true,
                    RedirectStandardOutput = true, RedirectStandardError = true, StandardInputEncoding = new UTF8Encoding(false),
                    StandardOutputEncoding = Encoding.UTF8,
                };
                start.Environment["WSL_UTF8"] = "1";
                foreach (var argument in WslComputer.AsAgent("/bin/bash", "-c", SandboxAccount.CodexUsageCommand.Replace("\r\n", "\n")))
                    start.ArgumentList.Add(argument);
            }
            else
            {
                string exe = ThisPcRunner.FindCodex() ?? throw new PrivateComputerException("Install the Codex CLI on this PC.");
                string profile = ThisPcAccount.CodexProfile(ModelProvider.CodexAccount);
                if (!Directory.Exists(profile)) return null;
                start = ThisPcRpc.StartInfo(exe, profile, profile);
                start.Environment["CODEX_HOME"] = profile;
                foreach (var argument in CodexUsageCommand.Arguments(ThisPcAccount.CodexOptions))
                    start.ArgumentList.Add(argument);
            }

            await using var rpc = new ThisPcRpc(start, "Codex");
            await rpc.Request("initialize", new
            {
                clientInfo = new { name = "agent_s", title = "Agent S", version = "1.0" },
                capabilities = new { experimentalApi = true, requestAttestation = false },
            }, token);
            await rpc.Write(new { jsonrpc = "2.0", method = "initialized" }, token);
            var account = await rpc.Request("account/read", new { refreshToken = false }, token);
            if (account.Get("account").String("type") != "chatgpt") return null;
            var rates = await rpc.Request("account/rateLimits/read", new { }, token);
            if (App.Core is not { } core) return null;
            var reply = await core.SendRequestAsync("NormalizeQuota", new { provider = "codex", raw_data = rates }, token);
            if (reply is null) return null;
            using var document = JsonDocument.Parse(reply);
            var quota = document.RootElement.Get("data");
            if (document.RootElement.String("status") != "Ok" || !quota.Get("percent_left").TryInt(out int left) || left is < 0 or > 100 ||
                !long.TryParse(quota.String("reset_time"), NumberStyles.None, CultureInfo.InvariantCulture, out long timestamp) ||
                timestamp is <= 0 or > 253402300799)
                return null;
            var resetAt = DateTimeOffset.FromUnixTimeSeconds(timestamp);
            return resetAt > DateTimeOffset.UtcNow ? new SubscriptionWeeklyUsage(100 - left, resetAt) : null;
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested)
        { throw new PrivateComputerException("Codex didn't return weekly usage in time."); }
    }
}
