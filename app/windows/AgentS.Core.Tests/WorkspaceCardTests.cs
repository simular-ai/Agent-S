using AgentS.Core;

internal static class WorkspaceCardTests
{
    public static async Task Run(Action<bool, string> check)
    {
        var folder = Directory.CreateTempSubdirectory("agent-s-card-test-");
        try
        {
            var root = folder.FullName;
            var repo = folder.CreateSubdirectory("project");
            var source = repo.CreateSubdirectory("src");
            File.WriteAllText(Path.Combine(repo.FullName, ".git"), "gitdir: worktree-metadata\n");
            File.WriteAllText(Path.Combine(source.FullName, "Example App.slnx"), "<Solution />");

            var empty = WorkspaceCard.Discover(root);
            check(empty.RepoPath == "" && empty.BuildCommand == "" && empty.TestCommand == "",
                "A folder containing a checkout does not inherit its project commands");
            var card = WorkspaceCard.Discover(source.FullName);
            check(card.RepoPath == repo.FullName && card.Machine.StartsWith(Environment.MachineName, StringComparison.Ordinal) &&
                card.BuildCommand == "dotnet build './Example App.slnx' (in src)" &&
                card.TestCommand == "dotnet test './Example App.slnx' (in src)" && card.MergeRule == WorkspaceCard.StandingMergeRule,
                "The card finds a worktree root and gives commands for its actual solution");

            var expected = $"""
                # This project

                Written once by Agent S the first time an agent worked in this folder. Edit it freely: Agent S never replaces it.

                - Repository: {card.RepoPath}
                - Notes: start with the notes the repository keeps (`LESSONS.md`, `README.md`) before changing code.
                - Machine: {card.Machine}
                - Build: {card.BuildCommand}
                - Test: {card.TestCommand}
                - Merging: {card.MergeRule}

                Your saved notes are already in your prompt. Do not look for them, or for any memory file, on disk: nothing on this machine's filesystem is your memory.
                """.Replace("\r\n", "\n") + "\n";
            check(card.Markdown == expected, "The card renders the same Markdown as macOS");
            var args = ThisPcAgent.ClaudeArguments("task", null, "pc", "{}", workspaceCard: card);
            check(args[args.IndexOf("--system-prompt") + 1].EndsWith("\n\n" + card.PromptSection, StringComparison.Ordinal),
                "Claude launch arguments carry the workspace facts in the system prompt");

            check(WorkspaceCard.Install(source.FullName) &&
                WorkspaceCard.Read(source.FullName) == expected,
                "Install discovers the current project and publishes its Markdown in the working folder");

            var target = Path.Combine(repo.FullName, WorkspaceCard.FileName);
            File.WriteAllText(target, "# User-owned project instructions\n");
            check(!WorkspaceCard.Install(repo.FullName) && !card.WriteIfAbsent(repo.FullName) &&
                WorkspaceCard.Read(repo.FullName) == "# User-owned project instructions\n", "An existing card is preserved and read back unchanged");

            var occupied = folder.CreateSubdirectory("occupied");
            var occupiedTarget = occupied.CreateSubdirectory(WorkspaceCard.FileName);
            check(!WorkspaceCard.Install(occupied.FullName) && WorkspaceCard.Read(occupied.FullName) is null && Directory.Exists(occupiedTarget.FullName),
                "An existing directory at the card path is preserved");

            var race = folder.CreateSubdirectory("race");
            var raceTarget = Path.Combine(race.FullName, WorkspaceCard.FileName);
            var largeCard = card with { BuildCommand = new string('a', 2 * 1024 * 1024) };
            var complete = largeCard.Markdown;
            using var readerReady = new ManualResetEventSlim();
            using var finished = new CancellationTokenSource();
            var reader = Task.Factory.StartNew(() =>
            {
                readerReady.Set();
                while (!finished.IsCancellationRequested)
                    if (File.Exists(raceTarget) && File.ReadAllText(raceTarget) != complete) return false;
                return File.Exists(raceTarget) && File.ReadAllText(raceTarget) == complete;
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            readerReady.Wait();
            bool[] wrote;
            bool readWholeCard;
            try
            {
                wrote = await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(() => largeCard.WriteIfAbsent(race.FullName))));
            }
            finally
            {
                finished.Cancel();
                readWholeCard = await reader;
            }
            check(wrote.Count(value => value) == 1 && readWholeCard && Directory.GetFiles(race.FullName).Length == 1,
                "Concurrent installs publish exactly one whole card and clean their temporary files");
        }
        finally { folder.Delete(recursive: true); }
    }
}
