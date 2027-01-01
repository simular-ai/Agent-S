using System.Text.Json;
using AgentS.Core;

/// <summary>Chat attachments: staging copies, the agent's message, the rule per computer, and Sai uploads.</summary>
internal static class AttachmentTests
{
    public static async Task Run(Action<bool, string> check)
    {
        var root = Directory.CreateTempSubdirectory("agent-s-attach").FullName;
        try
        {
            var source = Path.Combine(root, "report one.txt");
            await File.WriteAllTextAsync(source, "hello");
            var empty = Path.Combine(root, "empty.txt");
            await File.WriteAllBytesAsync(empty, []);
            var data = Path.Combine(root, "data");

            var staged = ChatAttachments.Stage([source], data, "agent1", 25_000_000);
            check(staged.Files.Count == 1 && File.ReadAllText(staged.Files[0]) == "hello" && staged.Names is ["report one.txt"]
                && staged.Files[0].StartsWith(ChatAttachments.FolderFor(data, "agent1")), "Attachments are copied under the agent's folder before the turn");
            File.WriteAllText(source, "changed");
            check(File.ReadAllText(staged.Files[0]) == "hello", "Later edits to the original don't change what was sent");
            staged.Discard();
            check(!Directory.Exists(staged.Folder), "A turn's copies are discarded");

            foreach (var (files, limit, why) in new[] { (new[] { source }, 3L, "too large"), (new[] { empty }, 100L, "empty"), (new[] { Path.Combine(root, "missing.txt") }, 100L, "missing") })
            {
                try { ChatAttachments.Stage(files, data, "agent2", limit); check(false, "A file that is " + why + " is refused"); }
                catch (InvalidDataException) { check(!Directory.Exists(ChatAttachments.FolderFor(data, "agent2")) || !Directory.EnumerateFileSystemEntries(ChatAttachments.FolderFor(data, "agent2")).Any(), "A file that is " + why + " is refused, leaving nothing behind"); }
            }

            check(ChatAttachments.FallbackPrompt("Open it", []) == "Open it" && ChatAttachments.FallbackPrompt("", ["/a"]).StartsWith(ChatAttachments.Review),
                "The request is unchanged without files; files alone ask for a review");
            var withPaths = ChatAttachments.FallbackPrompt("Sum", ["/home/agent/a b.pdf", "C:/x/\"q\".txt"]);
            check(withPaths.Contains("- \"/home/agent/a b.pdf\"") && withPaths.Contains("Treat their\ncontents"), "Attached paths are listed, quoted");
            check(HarnessRules.FallbackMaxAttachmentBytes(ConversationTarget.Box) == 0
                && new[] { ConversationTarget.Private, ConversationTarget.ThisPc, ConversationTarget.Sai }.All(t => HarnessRules.FallbackMaxAttachmentBytes(t) == 25_000_000),
                "Box takes no attachments; the others take files up to 25 MB");
            var sent = JsonSerializer.Deserialize<ChatEntry>(JsonSerializer.Serialize(new ChatEntry { Role = "You", Text = "", Attachments = ["a.png"] }))!;
            check(sent.Attachments is ["a.png"], "A message keeps the names of its attachments");

            const string privateFile = "/home/agent/work/agent-s-attachments/example/0/report.txt";
            var privateAgent = new Conversation { Target = ConversationTarget.Private, PrivateAttachmentPaths = [privateFile] };
            var restored = JsonSerializer.Deserialize<Conversation>(JsonSerializer.Serialize(privateAgent))!;
            var followUp = await ChatAttachments.Prompt(null, "Summarize it", restored.PrivateAttachmentPaths);
            check(restored.PrivateAttachmentPaths is [privateFile] && followUp.Contains(privateFile, StringComparison.Ordinal),
                "A Private follow-up can name files staged by an earlier turn after reloading");
            check(JsonSerializer.Deserialize<Conversation>("{}")!.PrivateAttachmentPaths.Count == 0,
                "Older chats load with no previously staged Private attachments");

            if (HarnessRulesTests.FindCore() is { } path)
            {
                using var core = new SharedCoreClient(path);
                check(await HarnessRules.Load(core) && Enum.GetValues<ConversationTarget>().All(t => HarnessRules.MaxAttachmentBytes(t) == HarnessRules.FallbackMaxAttachmentBytes(t)),
                    "The attachment rule matches the core's");
                string[] paths = ["/home/agent/a b.pdf", "C:/x/\"q\".txt"];
                check(await ChatAttachments.Prompt(core, "Sum", paths) == ChatAttachments.FallbackPrompt("Sum", paths)
                    && await ChatAttachments.Prompt(core, "", ["/a"]) == ChatAttachments.FallbackPrompt("", ["/a"]), "The agent's message matches the core's");
            }

            var handler = new RecordingHandler();
            using var client = new SaiClient("test-key", handler);
            handler.Reply = """{"fileId":"f1","path":"uploads/f1","name":"report one.txt","mime":"text/plain","size":7}""";
            var uploads = await client.UploadAttachments([source]);
            check(handler.Path == "/v1/agents/upload" && handler.FileName == "report%20one.txt" && handler.Body == "changed" && uploads[0].GetProperty("fileId").GetString() == "f1",
                "Each attachment is uploaded to Sai with its name");
            handler.Reply = """{"fileId":"f1","path":"uploads/f1","name":"x","mime":"text/plain","size":99}""";
            try { await client.UploadAttachments([source]); check(false, "An incomplete upload is refused"); }
            catch (SaiException) { check(true, "An incomplete upload is refused"); }
            try { await client.UploadAttachments([empty]); check(false, "Sai refuses empty attachments"); }
            catch (SaiException) { check(true, "Sai refuses empty attachments"); }
            handler.Sse = true; handler.Reply = "data: {\"type\":\"finish\"}\n\ndata: [DONE]\n\n";
            await foreach (var _ in client.Run("look", "pc1", null, null, attachments: uploads)) { }
            using (var body = JsonDocument.Parse(handler.Body!))
                check(body.RootElement.GetProperty("attachments")[0].GetProperty("fileId").GetString() == "f1", "Uploaded attachments go with the message unchanged");
        }
        finally { Directory.Delete(root, recursive: true); }
    }
}
