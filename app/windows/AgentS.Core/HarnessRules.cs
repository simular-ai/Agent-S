using System.Collections.Concurrent;
using System.Text.Json;

namespace AgentS.Core;

/// <summary>
/// Which harnesses each computer offers, from the shared core (<c>agents-core</c>, app/shared/src/harnesses.rs),
/// so macOS and Windows offer the same choices. The app asks once at launch and keeps the answer. Until then,
/// or if the core is missing, <see cref="Fallback"/> applies; a test checks that it matches the core.
/// </summary>
public static class HarnessRules
{
    public const string ClaudeCode = "claude-code", Codex = "codex", DeepSeek = "deepseek", Sai = "sai";

    private static readonly ConcurrentDictionary<ConversationTarget, IReadOnlyList<string>> loaded = new();
    private static readonly ConcurrentDictionary<ConversationTarget, bool> loadedAutoApprove = new();

    /// <summary>The approval mode before the person picks one: only the Private sandbox runs without asking.</summary>
    public static bool AutoApprovesByDefault(ConversationTarget target) =>
        loadedAutoApprove.TryGetValue(target, out var auto) ? auto : FallbackAutoApproves(target);

    /// <summary>The same rule as the core, for when it is unavailable.</summary>
    public static bool FallbackAutoApproves(ConversationTarget target) => target == ConversationTarget.Private;

    private static readonly ConcurrentDictionary<ConversationTarget, long> loadedAttachmentLimit = new();

    /// <summary>One attached file's limit in bytes; 0 where the chat can't attach files (Box, as on macOS).</summary>
    public static long MaxAttachmentBytes(ConversationTarget target) =>
        loadedAttachmentLimit.TryGetValue(target, out var limit) ? limit : FallbackMaxAttachmentBytes(target);

    public static bool AcceptsAttachments(ConversationTarget target) => MaxAttachmentBytes(target) > 0;

    /// <summary>The same rule as the core, for when it is unavailable.</summary>
    public static long FallbackMaxAttachmentBytes(ConversationTarget target) => target == ConversationTarget.Box ? 0 : 25_000_000;

    /// <summary>The core's name for the computer an agent works on.</summary>
    public static string ComputerName(ConversationTarget target) => target switch
    {
        ConversationTarget.Sai => "sai",
        ConversationTarget.Private => "sandbox",
        ConversationTarget.ThisPc => "this-computer",
        ConversationTarget.Box => "box",
        _ => throw new ArgumentOutOfRangeException(nameof(target)),
    };

    /// <summary>The same rule as the core, for when it is unavailable.</summary>
    public static IReadOnlyList<string> Fallback(ConversationTarget target) =>
        target switch
        {
            ConversationTarget.Sai => [Sai],
            ConversationTarget.Box => [ClaudeCode, Codex, DeepSeek],
            _ => [ClaudeCode, Codex, DeepSeek, Sai],
        };

    /// <summary>The harness names for <paramref name="target"/>, in display order (the first is the default).</summary>
    public static IReadOnlyList<string> Names(ConversationTarget target) =>
        loaded.TryGetValue(target, out var names) ? names : Fallback(target);

    /// <summary>Asks the core for every computer's harnesses. False (keeping what was there) when it can't answer.</summary>
    public static async Task<bool> Load(SharedCoreClient core, CancellationToken cancellation = default)
    {
        var answers = new Dictionary<ConversationTarget, (IReadOnlyList<string> Names, bool AutoApproves, long Limit)>();
        foreach (var target in Enum.GetValues<ConversationTarget>())
        {
            var reply = await core.SendRequestAsync("HarnessChoices", new { computer = ComputerName(target) }, cancellation);
            if (Parse(reply) is not { } names || ParseAutoApproves(reply) is not { } auto || ParseAttachmentLimit(reply) is not { } limit) return false;
            answers[target] = (names, auto, limit);
        }
        foreach (var (target, answer) in answers)
        {
            loaded[target] = answer.Names; loadedAutoApprove[target] = answer.AutoApproves; loadedAttachmentLimit[target] = answer.Limit;
        }
        return true;
    }

    /// <summary>A core reply's default approval mode, or null when it has none.</summary>
    public static bool? ParseAutoApproves(string? reply)
    {
        if (string.IsNullOrWhiteSpace(reply)) return null;
        try
        {
            using var document = JsonDocument.Parse(reply);
            return document.RootElement.Get("data").Get("auto_approves_by_default").ValueKind switch
            {
                JsonValueKind.True => true,
                JsonValueKind.False => false,
                _ => null,
            };
        }
        catch (JsonException) { return null; }
    }

    /// <summary>A core reply's attachment limit (0 where none are taken), or null when it has none.</summary>
    public static long? ParseAttachmentLimit(string? reply)
    {
        if (string.IsNullOrWhiteSpace(reply)) return null;
        try
        {
            using var document = JsonDocument.Parse(reply);
            var data = document.RootElement.Get("data");
            if (data.Get("accepts_attachments").ValueKind is not (JsonValueKind.True or JsonValueKind.False)
                || data.Get("max_attachment_bytes") is not { ValueKind: JsonValueKind.Number } max || !max.TryGetInt64(out var bytes) || bytes < 0) return null;
            return data.Get("accepts_attachments").GetBoolean() ? bytes : 0;
        }
        catch (JsonException) { return null; }
    }

    /// <summary>The harness names in a core reply, or null for an error or an unexpected reply.</summary>
    public static IReadOnlyList<string>? Parse(string? reply)
    {
        if (string.IsNullOrWhiteSpace(reply)) return null;
        try
        {
            using var document = JsonDocument.Parse(reply);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("status", out var status) || status.GetString() != "Ok"
                || !root.TryGetProperty("data", out var data) || data.ValueKind != JsonValueKind.Object
                || !data.TryGetProperty("harnesses", out var list) || list.ValueKind != JsonValueKind.Array) return null;
            var names = new List<string>();
            foreach (var item in list.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.String || item.GetString() is not { Length: > 0 } name || names.Contains(name)) return null;
                names.Add(name);
            }
            return names.Count > 0 ? names : null;
        }
        catch (JsonException) { return null; }
    }

    /// <summary>The harnesses this app can run for <paramref name="target"/>, in the core's order. Sai is left out
    /// until the app has a Sai SDK runner.</summary>
    public static PrivateHarness[] Runnable(ConversationTarget target) =>
        Names(target).Select(ToPrivate).Where(h => h is not null).Select(h => h!.Value).ToArray();

    /// <summary>The app's harness for a shared name; null for Sai (not a <see cref="PrivateHarness"/>) or an unknown name.</summary>
    public static PrivateHarness? ToPrivate(string name) => name switch
    {
        ClaudeCode => PrivateHarness.ClaudeCode,
        Codex => PrivateHarness.Codex,
        DeepSeek => PrivateHarness.DeepSeek,
        _ => null,
    };
}
