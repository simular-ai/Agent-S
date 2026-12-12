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
        b.Active = false;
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
    }
}
