using System.Text.Json;

namespace AgentS.Core;

/// <summary>
/// The Box tools a harness gets when the app routes them itself (Codex, DeepSeek), as on macOS. The shared core
/// (app/shared/src/box_tools.rs) decides which tools are exposed and binds every call to the agent's box; this only
/// sends them. Without the core, Box tools are refused rather than sent unchecked.
/// </summary>
public sealed class BoxAgentTools
{
    public const string CoreUnavailable = "Agent S could not reach its shared core, so Box tools are unavailable. Restart Agent S and try again.";

    private readonly BoxClient box;
    private readonly SharedCoreClient core;
    private readonly string? boxName;
    private readonly Dictionary<string, bool> acceptsBox;

    /// <summary>The tool definitions for the harness (name, description, inputSchema), without the box selector.</summary>
    public IReadOnlyList<JsonElement> Definitions { get; }

    private BoxAgentTools(BoxClient box, SharedCoreClient core, string? boxName, List<JsonElement> definitions, Dictionary<string, bool> acceptsBox) =>
        (this.box, this.core, this.boxName, Definitions, this.acceptsBox) = (box, core, boxName, definitions, acceptsBox);

    public static async Task<BoxAgentTools> Load(BoxClient box, SharedCoreClient? core, string? boxName, CancellationToken cancellation = default)
    {
        if (core is null) throw new BoxException(CoreUnavailable);
        var tools = await box.ListTools(cancellation);
        var data = Data(await core.SendRequestAsync("BoxAgentTools", new { tools, box_name = boxName }, cancellation));
        if (!data.TryGetProperty("tools", out var list) || list.ValueKind != JsonValueKind.Array
            || !data.TryGetProperty("accepts_box", out var scopes) || scopes.ValueKind != JsonValueKind.Object)
            throw new BoxException(CoreUnavailable);
        var accepts = new Dictionary<string, bool>(StringComparer.Ordinal);
        foreach (var scope in scopes.EnumerateObject())
            if (scope.Value.ValueKind is JsonValueKind.True or JsonValueKind.False) accepts[scope.Name] = scope.Value.GetBoolean();
        var definitions = list.EnumerateArray()
            .Where(t => t.ValueKind == JsonValueKind.Object && t.TryGetProperty("name", out var n) && n.GetString() is { } name && accepts.ContainsKey(name))
            .Select(t => t.Clone()).ToList();
        if (definitions.Count == 0) throw new BoxException("Simular Box returned no tools for this computer.");
        return new BoxAgentTools(box, core, boxName, definitions, accepts);
    }

    public bool Has(string name) => acceptsBox.ContainsKey(name);

    /// <summary>Runs one tool call on the agent's box. A Box tool error comes back in the result (<c>isError</c>).</summary>
    public async Task<JsonElement> Call(string name, JsonElement arguments, CancellationToken cancellation = default)
    {
        if (!acceptsBox.TryGetValue(name, out var accepts)) throw new BoxException("That Box tool is unavailable.");
        var scoped = Data(await core.SendRequestAsync("BoxScopeCall", new { name, arguments = arguments.ValueKind == JsonValueKind.Undefined ? (object?)null : arguments, accepts_box = accepts, box_name = boxName }, cancellation));
        if (scoped.ValueKind != JsonValueKind.Object) throw new BoxException(CoreUnavailable);
        return await box.CallRaw(name, scoped, cancellation);
    }

    /// <summary>The data of a successful core reply; a core error becomes its message, no reply the core-unavailable message.</summary>
    private static JsonElement Data(string? reply)
    {
        if (string.IsNullOrWhiteSpace(reply)) throw new BoxException(CoreUnavailable);
        try
        {
            using var document = JsonDocument.Parse(reply);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("status", out var status) || !root.TryGetProperty("data", out var data))
                throw new BoxException(CoreUnavailable);
            if (status.GetString() == "Ok") return data.Clone();
            throw new BoxException(data.ValueKind == JsonValueKind.String ? data.GetString()! : CoreUnavailable);
        }
        catch (JsonException) { throw new BoxException(CoreUnavailable); }
    }
}
