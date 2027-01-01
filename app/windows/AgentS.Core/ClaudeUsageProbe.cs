using System.Globalization;
using System.Text.Json;

namespace AgentS.Core;

public sealed record SubscriptionWeeklyUsage(int UsedPercent, DateTimeOffset ResetsAt);

/// <summary>Requests Claude Code's advertised local usage command without submitting a model prompt.</summary>
public static class ClaudeUsageProbe
{
    private const string UsageRequestId = "agent-s-usage";
    private const string Initialize = """{"type":"control_request","request_id":"agent-s-usage","request":{"subtype":"initialize"}}""";
    private const string RequestUsage = """{"type":"user","message":{"role":"user","content":[{"type":"text","text":"/usage"}]}}""";

    public static string[] Arguments =>
        ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
         "--tools", "", "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config",
         "--no-chrome", "--settings", ThisPcAgent.ClaudeAccountSettings];

    public static async Task<SubscriptionWeeklyUsage?> Read(TextReader output, TextWriter input, DateTimeOffset now, CancellationToken token)
    {
        await input.WriteLineAsync(Initialize.AsMemory(), token);
        await input.FlushAsync(token);
        bool requested = false;
        while (await output.ReadLineAsync(token) is { } line)
        {
            JsonElement value;
            try { using var document = JsonDocument.Parse(line); value = document.RootElement.Clone(); }
            catch (JsonException) { continue; }
            if (requested)
            {
                if (value.String("type") == "result") return Weekly(value, now);
                continue;
            }
            var reply = value.Get("response");
            if (value.String("type") != "control_response" ||
                reply.String("request_id") != UsageRequestId) continue;

            var response = reply.Get("response");
            var account = response.Get("account");
            if (reply.String("subtype") != "success" || account.String("apiProvider") != "firstParty" ||
                string.IsNullOrWhiteSpace(account.String("subscriptionType")) ||
                response.Get("commands") is not { ValueKind: JsonValueKind.Array } commands ||
                !commands.EnumerateArray().Any(command => command.String("name") == "usage" && command.Get("builtin").ValueKind == JsonValueKind.True))
                return null;
            await input.WriteLineAsync(RequestUsage.AsMemory(), token);
            await input.FlushAsync(token);
            await input.DisposeAsync();
            requested = true;
        }
        return null;
    }

    private static SubscriptionWeeklyUsage? Weekly(JsonElement value, DateTimeOffset now)
    {
        if (value.String("subtype") != "success" || value.Get("is_error").ValueKind != JsonValueKind.False ||
            !value.Get("usage").Get("input_tokens").TryInt(out int input) || input != 0 ||
            !value.Get("usage").Get("output_tokens").TryInt(out int output) || output != 0 ||
            value.String("result") is not { } result) return null;

        const string prefix = "Current week (all models): ", suffix = " (UTC)";
        var weekly = result.Split('\n', StringSplitOptions.TrimEntries).FirstOrDefault(line => line.StartsWith(prefix, StringComparison.Ordinal));
        if (weekly is null || !weekly.EndsWith(suffix, StringComparison.Ordinal)) return null;
        var fields = weekly[prefix.Length..^suffix.Length].Split("% used · resets ");
        if (fields.Length != 2 || !int.TryParse(fields[0], NumberStyles.None, CultureInfo.InvariantCulture, out int used) || used is < 0 or > 100)
            return null;

        const DateTimeStyles utc = DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal;
        int year = now.UtcDateTime.Year;
        foreach (int resetYear in new[] { year, year + 1 })
        {
            if (DateTimeOffset.TryParseExact(FormattableString.Invariant($"{resetYear} {fields[1]}"),
                ["yyyy MMM d 'at' h:mmtt", "yyyy MMM d 'at' htt"], CultureInfo.InvariantCulture, utc, out var reset) &&
                reset > now && reset <= now.AddDays(7))
                return new SubscriptionWeeklyUsage(used, reset);
        }
        return null;
    }
}
