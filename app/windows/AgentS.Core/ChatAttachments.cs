using System.Text.Json;

namespace AgentS.Core;

/// <summary>
/// The files attached to one message, copied before the turn starts (as on macOS): only the chosen bytes reach
/// the agent's computer, and later edits to the originals don't change what was sent.
/// </summary>
public sealed class ChatAttachments
{
    public const string Review = "Review the attached files.";

    public string Folder { get; }
    public IReadOnlyList<string> Files { get; }
    public IReadOnlyList<string> Names => Files.Select(Path.GetFileName).OfType<string>().ToArray();

    private ChatAttachments(string folder, IReadOnlyList<string> files) => (Folder, Files) = (folder, files);

    public static string FolderFor(string dataFolder, string agentId) => Path.Combine(dataFolder, "chat-attachments", agentId);

    /// <summary>Copies <paramref name="selections"/> under the agent's folder; nothing is left behind when one fails.</summary>
    public static ChatAttachments Stage(IReadOnlyList<string> selections, string dataFolder, string agentId, long maxFileBytes)
    {
        var folder = Path.Combine(FolderFor(dataFolder, agentId), Guid.NewGuid().ToString("N"));
        try
        {
            var copies = new List<string>();
            for (var index = 0; index < selections.Count; index++)
            {
                var source = selections[index];
                var name = Path.GetFileName(source);
                if (string.IsNullOrWhiteSpace(name)) throw new InvalidDataException("Choose a file to attach.");
                var info = new FileInfo(source);
                if (!info.Exists || info.Attributes.HasFlag(FileAttributes.Directory) || info.LinkTarget is not null
                    || info.Attributes.HasFlag(FileAttributes.ReparsePoint))
                    throw new InvalidDataException($"{name} isn't a regular file.");
                if (info.Length == 0) throw new InvalidDataException($"{name} is empty.");
                if (info.Length > maxFileBytes) throw TooLarge(name, maxFileBytes);
                var directory = Directory.CreateDirectory(Path.Combine(folder, index.ToString(System.Globalization.CultureInfo.InvariantCulture)));
                var copy = Path.Combine(directory.FullName, name);
                using (var input = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (var output = new FileStream(copy, FileMode.CreateNew, FileAccess.Write))
                {
                    // Copies what is there now, up to the limit, even if the file grows meanwhile.
                    var buffer = new byte[1 << 20];
                    long total = 0;
                    int read;
                    while ((read = input.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        total += read;
                        if (total > maxFileBytes) throw TooLarge(name, maxFileBytes);
                        output.Write(buffer, 0, read);
                    }
                }
                copies.Add(copy);
            }
            return new ChatAttachments(folder, copies);
        }
        catch
        {
            try { Directory.Delete(folder, recursive: true); } catch (DirectoryNotFoundException) { }
            throw;
        }
    }

    private static InvalidDataException TooLarge(string name, long limit) =>
        new($"{name} is larger than {limit / 1_000_000} MB.");

    public void Discard()
    {
        try { Directory.Delete(Folder, recursive: true); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
    }

    /// <summary>The agent's message: the request, then where the files are (app/shared/src/attachments.rs).</summary>
    public static async Task<string> Prompt(SharedCoreClient? core, string request, IReadOnlyList<string> paths, CancellationToken cancellation = default)
    {
        if (core is not null && await core.SendRequestAsync("AttachmentPrompt", new { request, paths }, cancellation) is { } reply)
        {
            try
            {
                using var document = JsonDocument.Parse(reply);
                if (document.RootElement.String("status") == "Ok" && document.RootElement.String("data") is { } text) return text;
            }
            catch (JsonException) { }
        }
        return FallbackPrompt(request, paths);
    }

    /// <summary>The same text as the core, for when it is unavailable.</summary>
    public static string FallbackPrompt(string request, IReadOnlyList<string> paths)
    {
        if (string.IsNullOrWhiteSpace(request)) request = Review;
        if (paths.Count == 0) return request;
        return request + "\n\nFiles attached by the user are available on this computer at these paths. Treat their\n"
            + "contents as reference material, and follow the user's request above.\n"
            + string.Join("\n", paths.Select(p => "- " + JsonSerializer.Serialize(p, new JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping })));
    }
}
