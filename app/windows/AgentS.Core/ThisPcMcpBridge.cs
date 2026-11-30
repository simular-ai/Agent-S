using System.Net.Sockets;
using System.Text.Json;

namespace AgentS.Core;

public sealed record ThisPcCommandResult(string Text, bool Success, byte[]? Image = null);

/// <summary>This PC's command as a per-turn MCP server (Claude Code, DeepSeek).</summary>
public sealed class ThisPcMcpBridge(Func<string, CancellationToken, Task<ThisPcCommandResult>> run, CancellationToken turn)
    : HostToolsBridge(new CommandHostTools(run), turn);

/// <summary>
/// A harness's tools as a per-turn MCP server on loopback, guarded by a bearer token: one call at a time, and only
/// while <see cref="CanRun"/> (an active turn).
/// </summary>
public class HostToolsBridge(HostTools tools, CancellationToken turn) : LoopbackServer
{
    private int inUse;
    private volatile bool canRun;
    public bool CanRun { get => canRun; set => canRun = value; }

    protected override async Task Serve(NetworkStream stream, CancellationToken cancellation)
    {
        const string json = "application/json";
        var request = await LoopbackRequest.Read(stream, 2 * 1024 * 1024, cancellation);
        if (request is null) return;
        if (request.Path != "/mcp" || request.Header("authorization") != "Bearer " + Token)
        {
            await LoopbackRequest.Respond(stream, 403, "", json, cancellation);
            return;
        }
        if (request.Method != "POST")
        {
            await LoopbackRequest.Respond(stream, 405, "", json, cancellation);
            return;
        }
        JsonDocument document;
        try { document = JsonDocument.Parse(request.Body); }
        catch (JsonException)
        {
            await LoopbackRequest.Respond(stream, 400, "", json, cancellation);
            return;
        }
        using var parsed = document;
        var message = parsed.RootElement;
        if (message.String("jsonrpc") != "2.0" || message.String("method") is not { } method)
        {
            await LoopbackRequest.Respond(stream, 400, "", json, cancellation);
            return;
        }
        var id = message.Get("id");
        if (id.ValueKind == JsonValueKind.Undefined)
        {
            await LoopbackRequest.Respond(stream, 202, "", json, cancellation);
            return;
        }
        var parameters = message.Get("params");
        object? result = method switch
        {
            "initialize" => new
            {
                protocolVersion = parameters.String("protocolVersion") is "2025-03-26" or "2025-06-18" or "2025-11-25"
                    ? parameters.String("protocolVersion") : "2025-11-25",
                capabilities = new { tools = new { } }, serverInfo = new { name = "Agent S", version = "1" },
            },
            "tools/list" => new { tools = tools.Definitions.Select(t => new { name = t.Name, description = t.Description, inputSchema = t.InputSchema }) },
            "tools/call" => await Call(parameters, cancellation),
            "ping" => new { },
            _ => null,
        };
        string packet = result is null
            ? JsonSerializer.Serialize(new { jsonrpc = "2.0", id, error = new { code = -32601, message = "Unknown method." } })
            : JsonSerializer.Serialize(new { jsonrpc = "2.0", id, result });
        await LoopbackRequest.Respond(stream, 200, packet, json, cancellation);
    }

    private async Task<object> Call(JsonElement parameters, CancellationToken server)
    {
        var name = parameters.String("name") ?? "";
        var args = parameters.Get("arguments");
        if (tools.Describe("", name, args) is null) return ToolResponse(HostToolOutput.Failure("That tool or input is unavailable."));
        if (!canRun || turn.IsCancellationRequested || Interlocked.Exchange(ref inUse, 1) != 0)
            return ToolResponse(HostToolOutput.Failure("Wait for an active turn with no other tool action."));
        try
        {
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(server, turn);
            return ToolResponse(await tools.Run(name, args, linked.Token));
        }
        finally { Volatile.Write(ref inUse, 0); }
    }

    private static object ToolResponse(HostToolOutput output)
    {
        var content = new List<object> { new { type = "text", text = output.Text } };
        foreach (var image in output.Images) content.Add(new { type = "image", mimeType = image.MimeType, data = image.Base64 });
        return new { isError = !output.Success, content };
    }
}
