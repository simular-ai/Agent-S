using System.Text.Json;

namespace AgentS.Core;

/// <summary>A Simular Box's tools for Codex and DeepSeek, chosen and scoped by <see cref="BoxAgentTools"/>.</summary>
public sealed class BoxHostTools(BoxAgentTools tools, string? boxName) : HostTools
{
    private const int MaxImageBase64 = 12 * 1024 * 1024;
    private static readonly string[] ImageTypes = ["image/png", "image/jpeg", "image/webp", "image/gif"];

    private readonly HostToolDefinition[] definitions = tools.Definitions
        .Select(d => new HostToolDefinition(d.String("name")!, d.String("description") ?? d.String("name")!, d.Get("inputSchema")))
        .ToArray();

    public override IReadOnlyList<HostToolDefinition> Definitions => definitions;
    public override string Instructions => Box.AgentInstructions(boxName);

    public override HarnessToolCall? Describe(string callId, string tool, JsonElement arguments)
    {
        if (!tools.Has(tool) || arguments.ValueKind is not (JsonValueKind.Object or JsonValueKind.Undefined or JsonValueKind.Null)) return null;
        var detail = arguments.ValueKind == JsonValueKind.Object ? arguments.GetRawText() : null;
        if (detail is { Length: > 2000 }) detail = detail[..2000] + "…";
        return new HarnessToolCall(callId, tool, arguments.ValueKind == JsonValueKind.Object ? HarnessStream.Summarize(tool, arguments) : tool, detail);
    }

    public override async Task<HostToolOutput> Run(string tool, JsonElement arguments, CancellationToken cancellation)
    {
        try { return Output(await tools.Call(tool, arguments, cancellation)); }
        catch (BoxException error) { return HostToolOutput.Failure(error.Message); }
    }

    /// <summary>Box's result as text and images; structured content when there is nothing else.</summary>
    public static HostToolOutput Output(JsonElement result)
    {
        var texts = new List<string>();
        var images = new List<HostToolImage>();
        if (result.Get("content") is { ValueKind: JsonValueKind.Array } content)
            foreach (var item in content.EnumerateArray())
                switch (item.String("type"))
                {
                    case "text" when item.String("text") is { } text:
                        texts.Add(text); break;
                    case "image" when item.String("mimeType") is { } mime && ImageTypes.Contains(mime)
                                      && item.String("data") is { Length: > 0 and <= MaxImageBase64 } data:
                        images.Add(new(mime, data)); break;
                }
        if (texts.Count == 0 && images.Count == 0 && result.Get("structuredContent") is { ValueKind: not JsonValueKind.Undefined } structured)
            texts.Add(structured.GetRawText());
        bool success = result.Get("isError").ValueKind != JsonValueKind.True;
        var output = string.Join("\n", texts);
        if (output.Length == 0) output = images.Count > 0 ? "Image attached." : "The Box tool returned no output.";
        return new(output, success, images);
    }
}
