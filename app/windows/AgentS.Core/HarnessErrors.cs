using System.Text.Json;
using System.Text.RegularExpressions;

namespace AgentS.Core;

/// <summary>
/// Turns a harness's failure ("401: {"message":"API key expired.",…}", "API Error: 402 {…}", "unexpected status 429 …")
/// into one sentence a person can act on: what happened and what to do next. Errors it doesn't recognize keep the
/// model server's own message, without the JSON around it.
/// </summary>
public static partial class HarnessErrors
{
    private const int MaxLength = 300;

    public static string Friendly(string? raw, string harness, ModelProvider provider)
    {
        if (string.IsNullOrWhiteSpace(raw)) return $"{harness} stopped without saying why. Send your message again to retry.";
        var text = raw.Trim();
        foreach (var prefix in new[] { "DeepSeek Harness stopped:", "API Error:" })
            if (text.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) text = text[prefix.Length..].Trim();

        // An HTTP status near the start ("401: {…}", "402 {…}", "unexpected status 429 Too Many Requests: …").
        var status = Status().Match(text.Length > 60 ? text[..60] : text) is { Success: true } found ? int.Parse(found.Value) : (int?)null;
        var message = Message(text) ?? text;
        string service = provider.UsesAccount() ? harness : provider == ModelProvider.OpenRouter ? "OpenRouter" : "Ollama";
        bool Says(params string[] words) => words.Any(w => message.Contains(w, StringComparison.OrdinalIgnoreCase));

        if (provider == ModelProvider.OpenRouter)
        {
            if (status == 401 || Says("invalid_token", "api key expired", "no auth credentials"))
                return Says("expired")
                    ? "Your OpenRouter key has expired. Add a new key in Settings › Accounts, then send again."
                    : "OpenRouter didn't accept your API key. Check it in Settings › Accounts, then send again.";
            if (status == 402 || Says("insufficient credits", "more credits"))
                return "Your OpenRouter account is out of credits. Add credits at openrouter.ai, then send again.";
            if (Says("data policy", "zero data retention", "zdr"))
                return "No Zero Data Retention endpoint serves this model. Choose a model marked \"ZDR available\" in Browse models, or turn off ZDR in Settings.";
            if (status == 404 || Says("no endpoints found", "is not a valid model"))
                return "OpenRouter can't run this model right now. Choose another model in the model menu, then send again.";
            if (status == 403 && Says("moderation", "flagged"))
                return "OpenRouter's moderation blocked this request. Rephrase it, or choose another model.";
        }
        if (provider.UsesAccount() && (status == 401 || Says("not logged in", "not authenticated")))
            return $"Sign in to your {provider.AccountName()} in Agent Settings, then send again.";
        if (status == 429 || Says("rate limit", "rate-limit", "too many requests"))
            return $"{service} is limiting how fast requests can be sent. Wait a moment, then send again.";
        if (status is >= 500 and < 600)
            return $"{service} had a problem on its side ({status}). Send your message again in a moment.";
        if (provider == ModelProvider.Ollama && Says("connection refused", "actively refused", "connect error"))
            return "Agent S couldn't reach Ollama on this PC. Start Ollama, then send again.";

        message = message.Trim();
        if (message.Length > MaxLength) message = message[..MaxLength].TrimEnd() + "…";
        return message.Length == 0 ? $"{harness} stopped with an error." : $"{harness} stopped: {message}";
    }

    /// <summary>The message inside a JSON error body ({"message":…}, {"error":{"message":…}} or {"error":"…"}), if any.</summary>
    private static string? Message(string text)
    {
        int start = text.IndexOf('{'), end = text.LastIndexOf('}');
        if (start < 0 || end <= start) return null;
        try
        {
            using var document = JsonDocument.Parse(text[start..(end + 1)]);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;
            if (root.TryGetProperty("error", out var error))
            {
                if (error.ValueKind == JsonValueKind.String) return error.GetString();
                if (error.ValueKind == JsonValueKind.Object && error.TryGetProperty("message", out var nested) && nested.ValueKind == JsonValueKind.String)
                    return nested.GetString();
            }
            return root.TryGetProperty("message", out var message) && message.ValueKind == JsonValueKind.String ? message.GetString() : null;
        }
        catch (JsonException) { return null; }
    }

    [GeneratedRegex(@"(?<!\d)[45]\d\d(?!\d)")]
    private static partial Regex Status();
}
