using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace AgentS.Core;

public sealed class GroupRoom
{
    public string Id { get; init; } = Guid.NewGuid().ToString("N");
    public string Name { get; set; } = "";
    public List<GroupMember> Members { get; init; } = [];
    public List<GroupRequest> Requests { get; init; } = [];
    public List<GroupAssignment> Assignments { get; init; } = [];

    /// <summary>
    /// "Auto approve" for every agent run in this room, as macOS's group header sets it. Null keeps the
    /// defaults: sandbox runs start automatically and other computers ask for approval.
    /// </summary>
    public bool? AutoApproveActions { get; set; }

    /// <summary>The same choice for members on the Private computer, which run the sandbox.</summary>
    public bool? AskBeforeSandboxRuns { get; set; }

    /// <summary>
    /// What the room's approval button shows: a room of sandbox members reports the sandbox default, a
    /// room of other computers reports <see cref="AutoApproveActions"/>, and a mixed room is null when
    /// they disagree, so the menu claims neither.
    /// </summary>
    [JsonIgnore]
    public bool? ApprovalSelection
    {
        get
        {
            bool sandboxAutoApproves = AskBeforeSandboxRuns != true;
            bool otherComputersAutoApprove = AutoApproveActions == true;
            var sessions = Members.Select(member => member.Session).ToArray();
            if (sessions.All(UsesLocalComputer)) return sandboxAutoApproves;
            if (!sessions.Any(UsesLocalComputer)) return otherComputersAutoApprove;
            return sandboxAutoApproves == otherComputersAutoApprove ? sandboxAutoApproves : null;
        }
    }

    /// <summary>Whether one member's run in this room approves its actions instead of asking.</summary>
    public bool AutoApprovesFor(Conversation session) => UsesLocalComputer(session)
        ? AskBeforeSandboxRuns != true
        : AutoApproveActions == true;

    /// <summary>Only the Private computer is the sandbox, as macOS's local computer is its Linux VM.</summary>
    private static bool UsesLocalComputer(Conversation session) => session.Target == ConversationTarget.Private;


    /// <summary>Changes when the room's transcript changes; lets the sidebar reuse a rendered room.</summary>
    [JsonIgnore] public long Revision { get; private set; }

    /// <summary>Marks the room's cached transcript stale after a message, reply or member change.</summary>
    public void Touch() => Revision++;

    private const string MentionStart = @"(?<![\p{L}\p{N}\p{M}_@./=\x5c])@";
    private static readonly Regex Mention = new(MentionStart + @"([a-zA-Z0-9][a-zA-Z0-9_-]*)");
    private static readonly Regex DraftMention = new(MentionStart + @"([\p{L}\p{N}\p{M}_-]*)\z");
    private static readonly Regex Continuation = new(
        @"\A(?:please[ \t,]+)?(?:continue|keep[ \t]+going|go[ \t]+on)(?:[ \t,]+please)?[ \t]*[.!?…]*\z",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    private static readonly Regex AssignmentWord = new(@"[\p{L}\p{N}]{3,}");
    private static readonly HashSet<string> CommonWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "and", "are", "can", "could", "for", "from", "have", "help", "into", "please", "that", "the",
        "then", "this", "want", "will", "with", "would", "you", "your",
    };

    public (int Start, string Query, GroupMember[] Members)? MentionSuggestions(string draft)
    {
        var match = DraftMention.Match(draft);
        if (!match.Success) return null;
        string query = match.Groups[1].Value;
        var matches = Members.Where(member => member.Active &&
            (member.Handle.Contains(query, StringComparison.OrdinalIgnoreCase)
                || member.Session.Name.Contains(query, StringComparison.CurrentCultureIgnoreCase))).ToArray();
        return matches.Length == 0 ? null : (match.Index, query, matches);
    }

    public IEnumerable<GroupMember> Recipients(string message, string? quotedMemberId, bool hasAttachments = false) =>
        Assign(message, quotedMemberId, hasAttachments).Members;

    /// <summary>
    /// Who takes a request, and why. A mention or quote decides; then a "continue" goes back to whoever
    /// answered last, a remembered assignment, a member the message names, a member whose computer or
    /// harness it mentions; and otherwise the least busy member, so unaddressed work spreads across the
    /// room instead of always landing on the first member. The same order as macOS's fallback picker.
    /// </summary>
    public GroupAssignmentDecision Assign(string message, string? quotedMemberId, bool hasAttachments = false)
    {
        var handles = Mention.Matches(message)
            .Select(match => match.Groups[1].Value).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var addressed = Members.Where(member => member.Active && (member.Id == quotedMemberId || handles.Contains(member.Handle))).ToArray();
        if (addressed.Length > 0)
        {
            var quoted = addressed.FirstOrDefault(member => member.Id == quotedMemberId);
            string why = quoted is null ? "you mentioned " + (addressed.Length == 1 ? "them" : "them all")
                : addressed.Length == 1 ? "you replied to them" : "you replied to " + quoted.Session.Name + " and mentioned the others";
            return new(addressed, why);
        }
        var active = Members.Where(member => member.Active).ToArray();
        var eligible = active.Where(member => !hasAttachments || HarnessRules.AcceptsAttachments(member.Session.Target)).ToArray();
        // Retain a recipient when no one supports attachments so the composer can report the limit.
        if (eligible.Length == 0)
            return new(active.Take(1).ToArray(), active.Length == 0 ? "" : "no member here accepts attachments");
        if (eligible.Length == 1)
            return new(eligible, active.Length == 1 ? "the only member" : "the only member that accepts attachments");

        if (Continuation.IsMatch(message.Trim()) && Requests.LastOrDefault() is { } last)
        {
            var previous = eligible.Where(member => last.Replies.Any(reply => reply.MemberId == member.Id)).ToArray();
            if (previous.Length > 0) return new(previous, "continues the last reply");
        }

        string example = AssignmentRequest(message);
        var terms = AssignmentTerms(example);
        var remembered = Assignments.AsEnumerable().Reverse()
            .Where(rule => (rule.HasAttachments is null || rule.HasAttachments == hasAttachments)
                && eligible.Any(member => member.Id == rule.MemberId))
            .Select(rule => (Rule: rule, Score: AssignmentScore(example, terms, rule.Request)))
            .Where(match => match.Score > 0)
            .OrderByDescending(match => match.Score)
            .FirstOrDefault().Rule;
        if (eligible.FirstOrDefault(member => member.Id == remembered?.MemberId) is { } preferred)
            return new([preferred], $"remembered for requests like “{Clip(remembered!.Request, 60)}”");

        // Whole words only, so "code" doesn't match "zipcode" and "Ann" doesn't match "Joanne".
        string request = " " + string.Join(" ", Words(example)) + " ";
        int Specificity(string phrase)
        {
            var tokens = Words(phrase);
            return tokens.Length > 0 && request.Contains(" " + string.Join(" ", tokens) + " ") ? tokens.Length : 0;
        }
        var named = eligible.Where(member => Specificity(member.Session.Name) > 0 || Specificity(member.Handle) > 0).ToArray();
        if (named.Length == 1) return new(named, "the request names them");

        var fits = eligible.Select(member => (Member: member, Fit: Capabilities(member.Session).Select(Specificity).DefaultIfEmpty(0).Max())).ToArray();
        int best = fits.Max(fit => fit.Fit);
        var shortlist = best > 0 ? fits.Where(fit => fit.Fit == best).Select(fit => fit.Member).ToArray() : eligible;
        string fitWhy = best > 0 ? "the request mentions " + Capabilities(shortlist[0].Session).First(word => Specificity(word) == best) : "";
        if (shortlist.Length == 1) return new(shortlist, fitWhy);

        // Least busy: nothing queued or running first, then the shortest queue, then whoever was asked least recently.
        var load = shortlist.Select((member, order) => (
            Member: member, Order: order,
            Pending: Requests.Sum(request => request.Replies.Count(reply => reply.MemberId == member.Id
                && reply.State is GroupReplyState.Queued or GroupReplyState.Running)),
            LastAsked: Requests.FindLastIndex(request => request.Replies.Any(reply => reply.MemberId == member.Id)))).ToArray();
        var chosen = load.OrderBy(item => item.Pending).ThenBy(item => item.LastAsked).ThenBy(item => item.Order).First();
        bool othersBusier = load.Any(item => item.Pending > chosen.Pending);
        string loadWhy = chosen.Pending == 0
            ? othersBusier ? "free while the others are working" : load.Any(item => item.LastAsked >= 0) ? "free, and asked least recently" : "free"
            : othersBusier ? "the shortest queue" : "everyone is busy; asked least recently";
        return new([chosen.Member], fitWhy.Length == 0 ? loadWhy : fitWhy + "; " + loadWhy);
    }

    /// <summary>What a message can say to reach a member: its computer and its harness.</summary>
    private static string[] Capabilities(Conversation session)
    {
        var words = new List<string>();
        switch (session.Target)
        {
            case ConversationTarget.ThisPc: words.AddRange(["this PC", "my PC", "my computer"]); break;
            case ConversationTarget.Private: words.AddRange(["sandbox", "Private computer"]); break;
            case ConversationTarget.Box: words.AddRange(["Simular Box", "cloud computer"]); break;
            case ConversationTarget.Sai: words.Add("Sai"); break;
        }
        switch (session.Harness)
        {
            case PrivateHarness.ClaudeCode: words.AddRange(["Claude Code", "Claude"]); break;
            case PrivateHarness.Codex: words.Add("Codex"); break;
            case PrivateHarness.DeepSeek: words.Add("DeepSeek"); break;
        }
        return words.ToArray();
    }

    private static readonly Regex Word = new(@"[\p{L}\p{N}]+");
    private static string[] Words(string text) => Word.Matches(text).Select(match => match.Value.ToLowerInvariant()).ToArray();
    private static string Clip(string text, int limit) => text.Length <= limit ? text : text[..limit].TrimEnd() + "\u2026";

    private static HashSet<string> AssignmentTerms(string text) => AssignmentWord.Matches(text)
        .Select(match => match.Value).Where(word => !CommonWords.Contains(word))
        .ToHashSet(StringComparer.OrdinalIgnoreCase);

    private static double AssignmentScore(string example, HashSet<string> terms, string saved)
    {
        if (SameRequest(example, saved)) return 2;
        var savedTerms = AssignmentTerms(saved);
        int shared = savedTerms.Count(terms.Contains);
        double score = shared < 2 ? 0 : (double)shared / (terms.Count + savedTerms.Count - shared);
        return score >= 0.45 ? score : 0;
    }

    public static bool SameRequest(string first, string second) =>
        string.Equals(first.Trim(), second.Trim(), StringComparison.OrdinalIgnoreCase);

    /// <summary>The group request row already shows the person's message; a reply draws only its own entries.</summary>
    public static bool ShowsInReply(ChatEntry entry) => entry.Role != "You";

    public string AssignmentRequest(string message) => Regex.Replace(
        Mention.Replace(message, match => Members.Any(member =>
            string.Equals(member.Handle, match.Groups[1].Value, StringComparison.OrdinalIgnoreCase)) ? "" : match.Value),
        @"\s+", " ").Trim();

    public bool CanRememberAssignment(GroupRequest request) =>
        !Continuation.IsMatch(request.Text.Trim()) && AssignmentTerms(AssignmentRequest(request.Text)).Count >= 2;

    public void RememberAssignment(GroupRequest request, GroupMember member)
    {
        string example = AssignmentRequest(request.Text);
        bool hasAttachments = request.AttachmentNames.Length > 0;
        Assignments.RemoveAll(rule => SameRequest(rule.Request, example)
            && (rule.HasAttachments is null || rule.HasAttachments == hasAttachments));
        Assignments.Add(new(example, member.Id, hasAttachments));
        if (Assignments.Count > 50) Assignments.RemoveRange(0, Assignments.Count - 50);
    }

    public GroupRequest AddRequest(string message, string? quotedMemberId = null, string? quote = null, ChatAttachments? attachments = null)
    {
        var request = new GroupRequest
        {
            Text = message, Quote = quote,
            AttachmentBatch = attachments is null ? null : Path.GetFileName(attachments.Folder),
            AttachmentNames = attachments?.Names.ToArray() ?? [],
        };
        var decision = Assign(message, quotedMemberId, attachments is not null);
        request.Replies.AddRange(decision.Members.Select(member => new GroupReply { MemberId = member.Id }));
        request.AssignmentReason = decision.Reason;
        if (request.Replies.Count == 0) throw new InvalidOperationException("Add a member to this group first.");
        Requests.Add(request);
        Touch();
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

public sealed record GroupAssignment(string Request, string MemberId, bool? HasAttachments = null);

/// <summary>The members a request goes to, and a short reason the transcript and composer can show.</summary>
public sealed record GroupAssignmentDecision(GroupMember[] Members, string Reason);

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
    /// <summary>Why the room chose these members, e.g. "free while the others are working". Null on older requests.</summary>
    public string? AssignmentReason { get; set; }
    public List<GroupReply> Replies { get; init; } = [];
}

public enum GroupReplyState { Queued, Running, Completed, Interrupted }

public sealed class GroupReply
{
    public string MemberId { get; init; } = "";
    public GroupReplyState State { get; set; }
    public List<ChatEntry> Entries { get; init; } = [];
}
