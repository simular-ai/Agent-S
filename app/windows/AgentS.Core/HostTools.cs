using System.Text.Json;

namespace AgentS.Core;

public sealed record HostToolImage(string MimeType, string Base64);

/// <summary>One tool result for a harness: its text and any images.</summary>
public sealed record HostToolOutput(string Text, bool Success, IReadOnlyList<HostToolImage> Images)
{
    public static HostToolOutput Failure(string text) => new(text, false, []);
}

/// <summary>A tool as a harness sees it (Codex dynamic tools and MCP tools/list use the same three fields).</summary>
public sealed record HostToolDefinition(string Name, string Description, object InputSchema);

/// <summary>
/// The tools the app runs for a harness on this PC (Codex's dynamic tools, DeepSeek's and Claude Code's MCP bridge):
/// This PC's command, or a Simular Box's tools.
/// </summary>
public abstract class HostTools
{
    public abstract IReadOnlyList<HostToolDefinition> Definitions { get; }
    /// <summary>The harness's system instructions for these tools.</summary>
    public abstract string Instructions { get; }
    /// <summary>The call as shown in the chat, or null when the tool or its input is unavailable.</summary>
    public abstract HarnessToolCall? Describe(string callId, string tool, JsonElement arguments);
    /// <summary>Runs a call that <see cref="Describe"/> accepted.</summary>
    public abstract Task<HostToolOutput> Run(string tool, JsonElement arguments, CancellationToken cancellation);
}

/// <summary>This PC's one tool: a Git Bash command, checked by the app's approval gate.</summary>
public sealed class CommandHostTools(Func<string, CancellationToken, Task<ThisPcCommandResult>> run, string instructions = "") : HostTools
{
    private static readonly HostToolDefinition[] definitions =
        [new(ThisPcAgent.CommandTool, ThisPcAgent.CommandDescription, ThisPcAgent.CommandSchema)];

    public override IReadOnlyList<HostToolDefinition> Definitions => definitions;
    public override string Instructions => instructions;

    public override HarnessToolCall? Describe(string callId, string tool, JsonElement arguments) =>
        tool == ThisPcAgent.CommandTool && arguments.String("command") is { } shell ? new HarnessToolCall(callId, "Bash", shell, shell) : null;

    public override async Task<HostToolOutput> Run(string tool, JsonElement arguments, CancellationToken cancellation)
    {
        if (tool != ThisPcAgent.CommandTool || arguments.String("command") is not { } shell) return HostToolOutput.Failure("That tool or input is unavailable.");
        var result = await run(shell, cancellation);
        return new(result.Text, result.Success, result.Image is { } image ? [new("image/png", Convert.ToBase64String(image))] : []);
    }
}
