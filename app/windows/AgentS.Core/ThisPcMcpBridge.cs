using System.Net.Sockets;
using System.Text.Json;

namespace AgentS.Core;

public sealed record ThisPcCommandResult(string Text, bool Success, byte[]? Image = null);

public sealed class ThisPcMcpBridge(
    Func<string, CancellationToken, Task<ThisPcCommandResult>> run, CancellationToken turn) : LoopbackServer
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
            "tools/list" => new { tools = new[] { new { name = ThisPcAgent.CommandTool, description = ThisPcAgent.CommandDescription, inputSchema = ThisPcAgent.CommandSchema } } },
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
        var args = parameters.Get("arguments");
        if (parameters.String("name") != ThisPcAgent.CommandTool || args.String("command") is not { } shell)
            return ToolResponse(new("That tool or input is unavailable.", false));
        if (!canRun || turn.IsCancellationRequested || Interlocked.Exchange(ref inUse, 1) != 0)
            return ToolResponse(new("Wait for an active turn with no other PC action.", false));
        try
        {
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(server, turn);
            return ToolResponse(await run(shell, linked.Token));
        }
        finally { Volatile.Write(ref inUse, 0); }
    }

    private static object ToolResponse(ThisPcCommandResult result)
    {
        var content = new List<object> { new { type = "text", text = result.Text } };
        if (result.Image is { } image) content.Add(new { type = "image", mimeType = "image/png", data = Convert.ToBase64String(image) });
        return new { isError = !result.Success, content };
    }
}
