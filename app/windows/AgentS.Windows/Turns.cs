using AgentS.Core;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    /// <summary>
    /// One agent's running turn. Agents work at the same time. This PC agents run in parallel, each asking before
    /// every action; a Private computer, Box or Sai session runs one turn at a time, and a message for it waits in its queue.
    /// </summary>
    private sealed class AgentTurn(Conversation owner)
    {
        public Conversation Owner { get; } = owner;
        public CancellationTokenSource Cancellation { get; } = new();
        /// <summary>Prefixes the turn's streamed entries, so two turns never share an entry.</summary>
        public string Id { get; } = Guid.NewGuid().ToString("N");
        public bool StopRequested, Stopped;
        /// <summary>This PC: approve the rest of this turn's actions without asking.</summary>
        public bool ApproveRest;
        /// <summary>Sai: the session ID, once it arrives.</summary>
        public string? Session;
        /// <summary>The turn's own message, recorded as the source of notes it changes.</summary>
        public string UserEntryId = "";
    }

    private readonly Dictionary<Conversation, AgentTurn> turns = [];

    /// <summary>Whether any agent is working (updates and closing wait for all of them).</summary>
    private bool running => turns.Count > 0;

    private AgentTurn? TurnOf(Conversation? owner) => owner is not null && turns.TryGetValue(owner, out var current) ? current : null;

    private bool IsWorking(Conversation? owner) => TurnOf(owner) is not null;

    /// <summary>Prefixes the running turn's streamed entries for <paramref name="owner"/>.</summary>
    private string TurnId(Conversation owner) => TurnOf(owner)?.Id ?? "";

    /// <summary>Which lane an agent works in: turns in the same lane take turns. Each This PC agent has its own lane.</summary>
    private static string ComputerKey(Conversation owner) => owner.Target switch
    {
        ConversationTarget.Private => "private",
        ConversationTarget.ThisPc => "pc:" + owner.Id,
        ConversationTarget.Box => "box:" + (owner.BoxName ?? "").Trim().ToLowerInvariant(),
        _ => "sai:" + owner.ComputerId,
    };

    /// <summary>The turn using <paramref name="owner"/>'s computer (its own or another agent's), if any.</summary>
    private AgentTurn? Blocking(Conversation owner) => turns.Values.FirstOrDefault(t => ComputerKey(t.Owner) == ComputerKey(owner));

    /// <summary>The running This PC turn of the agent with <paramref name="agentId"/>, if any.</summary>
    private AgentTurn? PcTurnOf(string agentId) => turns.Values.FirstOrDefault(t => t.Owner.Target == ConversationTarget.ThisPc && t.Owner.Id == agentId);

    /// <summary>Queued messages whose computer is free start now.</summary>
    private void StartWaiting()
    {
        foreach (var (agent, queue) in followUps.ToArray())
            if (conversations.Contains(agent) && queue.Items.Count > 0 && !queue.Paused && Blocking(agent) is null) SendNext(agent);
    }
}
