using System.Text.Json;
using AgentS.Core;

internal static class GroupRoomTests
{
    public static void Run(Action<bool, string> check)
    {
        var first = new Conversation { Name = "Editor", Target = ConversationTarget.ThisPc, SessionId = "individual-session",
            Entries = [new ChatEntry { Role = "You", Text = "Individual only" }] };
        var second = new Conversation { Name = "Editor", Target = ConversationTarget.Private, Harness = PrivateHarness.Codex };
        var room = new GroupRoom { Name = "Editing" };
        room.Members.Add(GroupMember.From(first, room.Members));
        room.Members.Add(GroupMember.From(second, room.Members));
        var a = room.Members[0];
        var b = room.Members[1];

        check(a.Id != first.Id && a.Session.SessionId is null && a.Session.Entries.Count == 0,
            "Group members inherit the configured route without individual history or sessions");
        check(a.MatchesRoute(first) && b.MatchesRoute(second), "Member copies match their source routes");
        first.ModelId = "another-model";
        check(!a.MatchesRoute(first), "Group dispatch requires confirmation after an agent's route changes");
        check(a.Handle == "editor" && b.Handle == "editor-2", "Duplicate display names get distinct mention handles");
        check(room.Recipients("Hello @editor-2", null).Select(member => member.Id).SequenceEqual([b.Id]),
            "A longer mention does not route to its shorter prefix");
        check(room.Recipients("Ask person@editor-2.example and @unknown", null).Select(member => member.Id).SequenceEqual([a.Id]),
            "An email address or unknown handle leaves the request text intact and uses the default route");

        var suggestions = room.MentionSuggestions("Ask @EDI");
        check(suggestions is { Start: 4, Query: "EDI" } && suggestions.Value.Members.SequenceEqual([a, b]),
            "The mention picker finds active members by handle case-insensitively");
        check(room.MentionSuggestions("person@edi") is null && room.MentionSuggestions("folder/@edi") is null
            && room.MentionSuggestions("Ask @unknown") is null,
            "Email addresses, paths and unknown handles stay plain text");
        var earlier = room.AddRequest("Earlier @editor-2");
        earlier.Replies[0].Entries.Add(new ChatEntry { Role = "Agent", Text = "Relevant room reply" });
        earlier.Replies[0].State = GroupReplyState.Completed;
        var current = room.AddRequest("Follow up @editor-2", a.Id, "Original quote");
        room.AddRequest("Newer question");
        check(current.Replies.Select(reply => reply.MemberId).SequenceEqual([a.Id, b.Id]),
            "Quoted-member routing includes any explicitly named member");
        var prompt = room.Prompt(current);
        check(prompt.Contains("Original quote") && prompt.Contains("Relevant room reply") &&
              !prompt.Contains("Individual only") && !prompt.Contains("Newer question"),
            "The request sees its quote and earlier room context without later or individual messages");
        room.Assignments.Add(new("Newer question", b.Id));
        check(room.Recipients(" newer QUESTION ", null).Single() == b &&
            room.Recipients("Newer question", a.Id).Single() == a,
            "Remembered assignments match repeated requests and yield to a quoted member");
        var restored = JsonSerializer.Deserialize<GroupRoom>(JsonSerializer.Serialize(room))!;
        check(restored.Recipients("Newer question", null).Single().Id == b.Id, "Group assignment memory survives reload");
        var example = room.AddRequest("@editor-2 review release notes");
        room.RememberAssignment(example, b);
        var similar = room.AddRequest("Please review the release notes before shipping");
        check(similar.Replies.Single().MemberId == b.Id && room.Recipients("Review the budget", null).Single() == a,
            "A manually remembered assignment routes similar work and leaves unrelated work alone");
        check(room.Recipients("@editor review release notes", null).Single() == a &&
            room.Recipients("Review release notes", a.Id).Single() == a,
            "An explicit mention or quote takes precedence over a remembered assignment");
        check(room.Recipients("Review release notes", null, hasAttachments: true).Single() == a,
            "New assignments only match requests with the same attachment context");
        var reloadedRules = JsonSerializer.Deserialize<GroupRoom>(JsonSerializer.Serialize(room))!;
        check(reloadedRules.Recipients("Review updated release notes", null).Single().Id == b.Id,
            "Similarity routing survives reload of a newly remembered assignment");
        b.Active = false;
        check(room.MentionSuggestions("@editor-2") is null, "Former members are not suggested");
        check(room.Recipients("Newer question", null).Single() == a, "Saved rules fall back when the assigned member becomes inactive");
        check(restored.Requests[0].Replies[0].Entries[0].Text == "Relevant room reply" &&
              restored.Requests[1].Replies.Count == 2 && restored.Requests[1].Replies.All(reply => reply.State == GroupReplyState.Queued),
            "Room transcript order, reply targets and queued work survive reload");

        var revisionRoom = new GroupRoom { Name = "Revision" };
        revisionRoom.Members.Add(GroupMember.From(first, revisionRoom.Members));
        long before = revisionRoom.Revision;
        revisionRoom.AddRequest("A new request");
        check(revisionRoom.Revision > before &&
              JsonSerializer.Deserialize<GroupRoom>(JsonSerializer.Serialize(revisionRoom))!.Revision == 0,
            "A transcript change bumps the room revision, which is not saved");
        check(!GroupRoom.ShowsInReply(new ChatEntry { Role = "You", Text = "Once" }) &&
              GroupRoom.ShowsInReply(new ChatEntry { Role = "Agent", Text = "Reply" }),
            "A group reply never draws a second copy of the person's message");

        var sandbox = new Conversation { Name = "Sandbox", Target = ConversationTarget.Private };
        var cloud = new Conversation { Name = "Cloud", Target = ConversationTarget.Box };
        var mixed = new GroupRoom { Name = "Mixed" };
        mixed.Members.Add(GroupMember.From(sandbox, mixed.Members));
        mixed.Members.Add(GroupMember.From(cloud, mixed.Members));
        check(mixed.ApprovalSelection is null && mixed.AutoApprovesFor(sandbox) && !mixed.AutoApprovesFor(cloud),
            "A mixed room starts the sandbox without asking and asks other computers, so its button claims neither");
        mixed.AutoApproveActions = true;
        mixed.AskBeforeSandboxRuns = false;
        check(mixed.ApprovalSelection == true && mixed.AutoApprovesFor(sandbox) && mixed.AutoApprovesFor(cloud),
            "Auto approve in a room covers every member's run, sandbox or other computer");
        mixed.AutoApproveActions = false;
        mixed.AskBeforeSandboxRuns = true;
        check(mixed.ApprovalSelection == false && !mixed.AutoApprovesFor(sandbox) && !mixed.AutoApprovesFor(cloud),
            "Ask for approval in a room covers every member's run, sandbox or other computer");
        var reloadedApproval = JsonSerializer.Deserialize<GroupRoom>(JsonSerializer.Serialize(mixed))!;
        check(reloadedApproval.ApprovalSelection == false && !reloadedApproval.AutoApprovesFor(cloud),
            "The room's approval choice survives reload");
        var sandboxOnly = new GroupRoom { Name = "Sandbox only" };
        sandboxOnly.Members.Add(GroupMember.From(sandbox, sandboxOnly.Members));
        check(sandboxOnly.ApprovalSelection == true, "A sandbox-only room shows the automatic sandbox default");
        var cloudOnly = new GroupRoom { Name = "Other computers" };
        cloudOnly.Members.Add(GroupMember.From(cloud, cloudOnly.Members));
        check(cloudOnly.ApprovalSelection == false, "Other computers keep asking until the room says otherwise");
        var writer = new Conversation { Name = "Writer", Target = ConversationTarget.ThisPc, Harness = PrivateHarness.ClaudeCode };
        var coder = new Conversation { Name = "Coder", Target = ConversationTarget.Private, Harness = PrivateHarness.Codex };
        var researcher = new Conversation { Name = "Researcher", Target = ConversationTarget.Box };
        var team = new GroupRoom { Name = "Team" };
        foreach (var source in new[] { writer, coder, researcher }) team.Members.Add(GroupMember.From(source, team.Members));
        var (w, c, r) = (team.Members[0], team.Members[1], team.Members[2]);
        var spread = new[] { "Summarize the meeting", "Draft the newsletter", "Plan the offsite" }
            .Select(text => team.AddRequest(text)).ToArray();
        check(spread.Select(request => request.Replies.Single().MemberId).SequenceEqual([w.Id, c.Id, r.Id]),
            "Unaddressed requests spread across free members instead of all going to the first");
        check(spread[0].AssignmentReason == "free" && spread[1].AssignmentReason == "free while the others are working",
            "Each automatic pick records why it was made");
        var fourth = team.AddRequest("Book the venue");
        check(fourth.Replies.Single().MemberId == w.Id && fourth.AssignmentReason == "everyone is busy; asked least recently",
            "When everyone is busy the member asked least recently takes the next request");
        spread[1].Replies[0].State = GroupReplyState.Completed;
        check(team.Assign("Check the budget", null) is { Members: [var freed], Reason: "free while the others are working" } && freed == c,
            "A member whose work finished is preferred over busy members");
        check(team.Assign("Ask the researcher about pricing", null) is { Members: [var namedMember], Reason: "the request names them" } && namedMember == r,
            "A request that names one member goes to that member");
        check(team.Assign("Run the tests in the sandbox", null).Members.Single() == c
              && team.Assign("Have Claude review it", null).Members.Single() == w
              && team.Assign("Have Claude review it", null).Reason.StartsWith("the request mentions Claude"),
            "A request that mentions a member's computer or harness goes to that member");
        check(team.Assign("Keep going", null).Members.Single() == w && team.Assign("Keep going", null).Reason == "continues the last reply",
            "A continuation goes back to whoever answered the last request");
        check(team.Assign("Ask the researcher to review these", null, hasAttachments: true).Members.Single() != r,
            "A member that can't take attachments isn't picked for a request with files");
        check(team.Assign("@researcher look", null) is { Members: [var mentioned], Reason: "you mentioned them" } && mentioned == r,
            "A mention still decides and says so");
        var reloadedTeam = JsonSerializer.Deserialize<GroupRoom>(JsonSerializer.Serialize(team))!;
        check(reloadedTeam.Requests[1].AssignmentReason == "free while the others are working",
            "The assignment reason survives reload");

    }
}
