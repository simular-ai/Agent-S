using System.Text.Json;

namespace AgentS.Core;

public static class ThisPcJson
{
    public static JsonElement Get(this JsonElement value, string key) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(key, out var child) ? child : default;

    public static string? String(this JsonElement value, string key) =>
        value.Get(key) is { ValueKind: JsonValueKind.String } item ? item.GetString() : null;

    public static bool TryInt(this JsonElement value, out int number)
    {
        number = 0;
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out number);
    }
}
