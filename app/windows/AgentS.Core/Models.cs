using System.Text.Json.Serialization;

namespace AgentS.Core;

public sealed record Computer(
    [property: JsonPropertyName("machineId")] string Id,
    string Name, string Kind, string? Os, bool Online, string? Status, bool CanWake)
{
    public string Availability => Kind == "own" ? (Online ? "Online" : "Offline") :
        Status?.ToLowerInvariant() switch
        {
            "hibernated" or "hibernating" => "Asleep",
            "provisioning" or "wakingup" => "Starting",
            "active" => "Running",
            _ => Online ? "Online" : "Offline"
        };
    public override string ToString() => $"{Name} · {Availability}";
}

public sealed record SaiModel(string Id, string Name, bool Allowed = true)
{
    public override string ToString() => Name;
}

[JsonConverter(typeof(JsonStringEnumConverter<ConversationTarget>))]
public enum ConversationTarget { Sai, Private, ThisPc, Box }

public sealed class Conversation
{
    public string Id { get; set; } = Guid.NewGuid().ToString("N");
    public string Name { get; set; } = "New agent";
    public ConversationTarget Target { get; set; } = ConversationTarget.Sai;
    public string ComputerId { get; set; } = "";
    public string? ModelId { get; set; }
    public string? SessionId { get; set; }
    /// <summary>Files already copied to this agent's Private computer for follow-up turns.</summary>
    public List<string> PrivateAttachmentPaths { get; set; } = [];
    /// <summary>The program that runs turns. Null defaults to Agent S for Private and Claude Code for This PC.</summary>
    public PrivateHarness? Harness { get; set; }
    /// <summary>The harness's own session to resume, per harness, so switching back continues where it was.</summary>
    public Dictionary<PrivateHarness, string> HarnessSessions { get; set; } = [];
    /// <summary>Account sessions use separate CLI profiles from Ollama and OpenRouter.</summary>
    public Dictionary<ModelProvider, string> AccountSessions { get; set; } = [];

    /// <summary>The harness for This PC and Box agents (the account's own harness when signed in with one).</summary>
    [JsonIgnore]
    public PrivateHarness ThisPcHarness => Provider.AccountHarness()
        ?? (Harness is PrivateHarness.Codex or PrivateHarness.DeepSeek ? Harness.Value : PrivateHarness.ClaudeCode);

    public string? HarnessSession(PrivateHarness harness) => Provider.UsesAccount()
        ? AccountSessions.GetValueOrDefault(Provider) : HarnessSessions.GetValueOrDefault(harness);

    public void SetHarnessSession(PrivateHarness harness, string? session)
    {
        if (Provider.UsesAccount())
        {
            if (session is null) AccountSessions.Remove(Provider);
            else AccountSessions[Provider] = session;
        }
        else if (session is null) HarnessSessions.Remove(harness);
        else HarnessSessions[harness] = session;
    }

    /// <summary>How the harness reaches its model.</summary>
    public ModelProvider Provider { get; set; } = ModelProvider.Ollama;
    /// <summary>
    /// "Ask for approval" (false) or "Auto approve" (true), as on macOS; null is the computer's default
    /// (<see cref="HarnessRules.AutoApprovesByDefault"/>). Reset when the agent's computer changes.
    /// </summary>
    public bool? AutoApprove { get; set; }
    /// <summary>Simular Box agents: the box to work on, by name; null is the account's default box.</summary>
    public string? BoxName { get; set; }
    /// <summary>The avatar color the person chose (Black, Blue, Green, Orange, Purple, Red, Teal), or null for the automatic one.</summary>
    public string? Color { get; set; }
    public List<ChatEntry> Entries { get; set; } = [];
    public override string ToString() => Name;

    /// <summary>A new agent with the same route and settings, but no conversation, session or attachments.</summary>
    public Conversation Clone(string name) => new()
    {
        Name = name, Target = Target, ComputerId = ComputerId, ModelId = ModelId,
        Harness = Harness, Provider = Provider, AutoApprove = AutoApprove, BoxName = BoxName, Color = Color,
    };

    /// <summary>"Claude Code · gemma4", "Sai · auto": the sidebar preview before there's a conversation, as on macOS.</summary>
    public string Summary() => Target switch
    {
        ConversationTarget.Sai => $"Sai · {(ModelId is null or "auto" ? "auto" : ModelId)}",
        _ when Provider.UsesAccount() => Provider.AccountName(),
        ConversationTarget.ThisPc => $"{ThisPcHarness.DisplayName()} · {ModelId ?? OllamaModels.Default}",
        ConversationTarget.Box => $"{ThisPcHarness.DisplayName()} · {ModelId ?? OllamaModels.Default}",
        _ => $"{(Harness is { } h && h.RunsInComputer() ? h.DisplayName() : "Agent S")} · {ModelId ?? OllamaModels.Default}",
    };
}

public sealed class ChatEntry
{
    public string Id { get; set; } = Guid.NewGuid().ToString("N");
    public string Role { get; set; } = "Sai";
    public string Text { get; set; } = "";
    /// <summary>Tool steps ("Activity"): the tool's name, the input shown in its details, its output, and how it ended.</summary>
    public string? Tool { get; set; }
    public string? Input { get; set; }
    public string? Output { get; set; }
    public bool Done { get; set; }
    public bool Failed { get; set; }
    // Approval URLs and controls are deliberately not persisted or replayed after restarting.
    [JsonIgnore] public string? ApprovalId { get; set; }
    [JsonIgnore] public Uri? ApprovalUrl { get; set; }
    [JsonIgnore] public bool LinkOnly { get; set; }
    [JsonIgnore] public bool Answered { get; set; }
    /// <summary>A This PC tool use waiting for the person: called with true to allow, false to deny.</summary>
    /// <summary>The names of the files attached to this message, shown under it (the files aren't kept).</summary>
    public List<string>? Attachments { get; set; }
    [JsonIgnore] public Action<bool>? LocalAnswer { get; set; }
    /// <summary>A "Start task" approval (Box, Private): Allow or Deny, no "for this task".</summary>
    [JsonIgnore] public bool StartsTask { get; set; }
}
