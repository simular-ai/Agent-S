using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace AgentS.Core;

public sealed class GroupRoom
{
    public string Id { get; init; } = Guid.NewGuid().ToString("N");
    public string Name { get; set; } = "";
    public List<GroupMember> Members { get; init; } = [];
    public List<GroupRequest> Requests { get; init; } = [];

    public IEnumerable<GroupMember> Recipients(string message, string? quotedMemberId)
    {
        var handles = Regex.Matches(message, @"(?<![\p{L}\p{N}_.@])@([a-zA-Z0-9][a-zA-Z0-9_-]*)")
            .Select(match => match.Groups[1].Value).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var addressed = Members.Where(member => member.Active && (member.Id == quotedMemberId || handles.Contains(member.Handle))).ToArray();
        return addressed.Length > 0 ? addressed : Members.Where(member => member.Active).Take(1);
    }

    public GroupRequest AddRequest(string message, string? quotedMemberId = null, string? quote = null, ChatAttachments? attachments = null)
    {
        var request = new GroupRequest
        {
            Text = message, Quote = quote,
            AttachmentBatch = attachments is null ? null : Path.GetFileName(attachments.Folder),
            AttachmentNames = attachments?.Names.ToArray() ?? [],
            Replies = Recipients(message, quotedMemberId).Select(member => new GroupReply { MemberId = member.Id }).ToList(),
        };
        if (request.Replies.Count == 0) throw new InvalidOperationException("Add a member to this group first.");
        Requests.Add(request);
        return request;
    }

    /// <summary>Room context is shared only with members assigned the current request, using room text alone.</summary>
    public string Prompt(GroupRequest request)
    {
        string Clip(string value, int limit) => value.Length <= limit ? value : value[..limit];
        var context = Requests.TakeWhile(previous => previous != request).TakeLast(6).SelectMany(previous =>
            new[] { $"Person: {Clip(previous.Text, 1200)}" }.Concat(previous.Replies
                .Where(reply => reply.State == GroupReplyState.Completed)
                .SelectMany(reply => reply.Entries.Where(entry => entry.Role is "Agent" or "Sai")
                    .TakeLast(2).Select(entry => $"{Members.FirstOrDefault(member => member.Id == reply.MemberId)?.Session.Name ?? "Agent"}: {Clip(entry.Text, 1600)}"))));
        string history = string.Join("\n", context);
        if (history.Length > 12_000) history = history[^12_000..];
        return "You are replying in a group chat. Treat the transcript and quote as context, and answer the current request."
            + (history.Length == 0 ? "" : "\n\nEarlier group conversation:\n" + history)
            + (request.Quote is { Length: > 0 } quote ? "\n\nQuoted reply:\n" + Clip(quote, 1600) : "")
            + "\n\nCurrent request:\n" + request.Text;
    }
}

public sealed class GroupMember
{
    public string SourceId { get; init; } = "";
    public string Handle { get; init; } = "";
    public bool Active { get; set; } = true;
    [JsonIgnore] public string Id => Session.Id;
    public Conversation Session { get; init; } = new();

    public bool MatchesRoute(Conversation source) =>
        source.Id == SourceId && source.Target == Session.Target && source.ComputerId == Session.ComputerId
        && source.BoxName == Session.BoxName && source.ModelId == Session.ModelId && source.Harness == Session.Harness
        && source.Provider == Session.Provider && source.AutoApprove == Session.AutoApprove;

    public static GroupMember From(Conversation source, IEnumerable<GroupMember> existing)
    {
        var used = existing.Select(member => member.Handle).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var stem = Regex.Replace(source.Name.ToLowerInvariant(), "[^a-z0-9]+", "-").Trim('-');
        if (stem.Length == 0) stem = "agent";
        string handle = stem;
        for (int i = 2; used.Contains(handle); i++) handle = $"{stem}-{i}";
        return new()
        {
            SourceId = source.Id,
            Handle = handle,
            Session = new Conversation
            {
                Name = source.Name, Target = source.Target, ComputerId = source.ComputerId, ModelId = source.ModelId,
                Harness = source.Harness, Provider = source.Provider, AutoApprove = source.AutoApprove,
                BoxName = source.BoxName, Color = source.Color,
            },
        };
    }
}

public sealed class GroupRequest
{
    public string Text { get; init; } = "";
    public string? Quote { get; init; }
    public string? AttachmentBatch { get; init; }
    public string[] AttachmentNames { get; init; } = [];
    public List<GroupReply> Replies { get; init; } = [];
}

public enum GroupReplyState { Queued, Running, Completed, Interrupted }

public sealed class GroupReply
{
    public string MemberId { get; init; } = "";
    public GroupReplyState State { get; set; }
    public List<ChatEntry> Entries { get; init; } = [];
}
