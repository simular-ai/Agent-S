using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

/// <summary>macOS chat details: the pill text, empty states with sample tasks, the status banner, jump to latest.</summary>
public sealed partial class MainWindow
{
    /// <summary>"{harness} · {model}", as the macOS pill reads.</summary>
    private string PillText(Conversation agent) => agent.Target switch
    {
        ConversationTarget.Sai => $"Sai · {(agent.ModelId is null or "auto" ? "auto" : models.FirstOrDefault(m => m.Id == agent.ModelId)?.Name ?? agent.ModelId)}",
        _ when agent.Provider.UsesAccount() => agent.Provider.AccountName(),
        ConversationTarget.ThisPc => $"{agent.ThisPcHarness.DisplayName()} · {ModelName(agent)}",
        ConversationTarget.Box => $"{agent.ThisPcHarness.DisplayName()} · {ModelName(agent)}",
        _ => $"{(agent.Harness is { } h && h.RunsInComputer() ? h.DisplayName() : "Agent S")} · {ModelName(agent)}",
    };

    private static string ModelName(Conversation agent) => agent.Provider switch
    {
        ModelProvider.ClaudeAccount or ModelProvider.CodexAccount => agent.ModelId ?? "Automatic",
        ModelProvider.OpenRouter => agent.ModelId ?? "OpenRouter",
        _ => OllamaModels.DisplayName(agent.ModelId ?? OllamaModels.Default),
    };

    private static readonly string[] StarterPrompts =
    [
        "Open example.com and summarize the page.",
        "Compare the Moon and Mars Wikipedia pages in two tabs.",
        "Save a short checklist to ~/work/checklist.txt and open it in the private computer's browser.",
    ];

    /// <summary>The macOS empty states, per kind of agent; Private agents also get three sample tasks.</summary>
    private void UpdateEmptyChat()
    {
        EmptyChat.Visibility = selected is null || selected.Entries.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        SamplePrompts.Children.Clear();
        if (selected is not { } agent)
        {
            EmptyChatTitle.Text = "Create an agent to get started";
            EmptyChatText.Text = "Agents work on a private computer on this PC, on this PC itself, or on a computer in the cloud. Choose + to create one.";
            return;
        }
        bool openRouter = agent.Provider == ModelProvider.OpenRouter;
        (EmptyChatTitle.Text, EmptyChatText.Text) = agent.Target switch
        {
            ConversationTarget.Sai => ("Sai works on your Sai computer", "All in one: Sai's agent, model and cloud computer. Nothing runs on this PC."),
            ConversationTarget.ThisPc => ("Works on this PC", "It uses your PC's apps, terminal and files. Before each step it shows you exactly what it will do, and runs it only when you allow it."),
            ConversationTarget.Box => ("Working on your Simular Box", "The agent runs in this app and uses only your box's tools."),
            _ => ("Private computer on this PC", openRouter
                ? "The private computer runs on this PC. OpenRouter processes model requests."
                : agent.Provider.UsesAccount() ? $"The private computer runs on this PC. {agent.Provider.AccountHarness()!.Value.DisplayName()} processes model requests online."
                : "The agent works in a Linux computer on this PC. Open the computer to watch or take over."),
        };
        if (agent.Target != ConversationTarget.Private || !PrivateComputer.IsConfigured) return;
        foreach (var prompt in StarterPrompts)
        {
            var row = new Grid { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.Children.Add(new TextBlock { Text = prompt, TextWrapping = TextWrapping.Wrap, FontSize = 14 });
            var arrow = new FontIcon { Glyph = "", FontSize = 12, Foreground = Theme("MutedText"), VerticalAlignment = VerticalAlignment.Center };
            Grid.SetColumn(arrow, 1); row.Children.Add(arrow);
            var button = new Button
            {
                Content = row, HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Stretch,
                Background = Theme("ChipBackground"), BorderThickness = new Thickness(0), CornerRadius = new CornerRadius(10), Padding = new Thickness(12, 8, 12, 8),
            };
            ToolTipService.SetToolTip(button, "Use this prompt as your draft");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetHelpText(button, "Loads this prompt in the draft");
            // Fills the draft to edit before sending; it doesn't send.
            button.Click += (_, _) => { Composer.Text = prompt; Composer.Focus(FocusState.Programmatic); Composer.SelectionStart = prompt.Length; };
            SamplePrompts.Children.Add(button);
        }
    }

    // ---- Private computer setup in the background ---------------------------------------------------

    /// <summary>The one Private computer setup running, started from New agent; it outlives the dialog.</summary>
    private Task? privateSetupTask;
    /// <summary>The setup's current step for the status bar ("Downloading Debian… 42%"), and its last failure.</summary>
    private string? privateSetupStatus, privateSetupError;
    private bool PrivateSetupRunning => privateSetupTask is { IsCompleted: false };

    private void ReportPrivateSetup(string? status, string? error = null)
    {
        privateSetupStatus = status; privateSetupError = error;
        UpdateStatusBanner();
    }

    /// <summary>The computer is ready: send the messages Private agents queued while it was being set up.</summary>
    private void PrivateSetupFinished()
    {
        Controls();
        _ = UpdateScreen();
        StartWaiting();
        StartGroupTurns();
    }

    // ---- Status banner above the composer ---------------------------------------------------------

    private sealed record ChatAccountState(bool Pending, bool SignedIn, string Text, string? Action = null);
    private readonly Dictionary<(ConversationTarget Target, ModelProvider Provider), ChatAccountState> chatAccounts = [];

    private ChatAccountState? GetChatAccountState(Conversation agent)
    {
        if (!agent.Provider.UsesAccount() || agent.Target is not (ConversationTarget.ThisPc or ConversationTarget.Private or ConversationTarget.Box))
            return null;
        if (agent.Target == ConversationTarget.Private && !HarnessRunner.Supported)
            return new(false, false, "Set up the WSL Private computer to sign in.");

        var key = (agent.Target, agent.Provider);
        if (!chatAccounts.ContainsKey(key)) _ = UpdateChatAccount(key);
        return chatAccounts[key];
    }

    private static ChatAccountState CheckedChatAccount(ModelProvider provider, bool signedIn) => signedIn
        ? new(false, true, "")
        : new(false, false, $"Sign in to your {provider.AccountName()} to chat.", "Sign in");

    private static Task<bool> CheckChatAccount((ConversationTarget Target, ModelProvider Provider) key, CancellationToken token = default) =>
        key.Target == ConversationTarget.Private
            ? HarnessRunner.IsAccountSignedIn(key.Provider, token)
            : ThisPcAccount.IsSignedIn(key.Provider, token);

    private async Task UpdateChatAccount((ConversationTarget Target, ModelProvider Provider) key, bool signIn = false)
    {
        if (chatAccounts.TryGetValue(key, out var current) && current.Pending) return;
        string account = key.Provider.AccountName();
        var request = new ChatAccountState(true, false,
            signIn ? $"Complete {account} sign-in in the sign-in window." : $"Checking {account} sign-in…");
        chatAccounts[key] = request;
        ChatAccountState result;
        try
        {
            if (signIn)
            {
                UpdateStatusBanner();
                if (key.Target == ConversationTarget.Private)
                    await HarnessRunner.SignIn(key.Provider, new Progress<string>(line =>
                    {
                        if (chatAccounts.TryGetValue(key, out var pending) && ReferenceEquals(pending, request))
                        {
                            chatAccounts[key] = request = request with { Text = line };
                            if (!windowClosed) UpdateStatusBanner();
                        }
                    }));
                else await ThisPcAccount.SignIn(key.Provider);
            }
            result = CheckedChatAccount(key.Provider, await CheckChatAccount(key));
        }
        catch (Exception error) when (error is PrivateComputerException or System.ComponentModel.Win32Exception or IOException or UnauthorizedAccessException)
        {
            string message = error is PrivateComputerException ? error.Message
                : signIn ? $"Could not open {account} sign-in." : $"Could not check {account} sign-in.";
            result = new(false, false, message, signIn ? "Sign in" : "Retry");
        }
        if (!chatAccounts.TryGetValue(key, out var pendingRequest) || !ReferenceEquals(pendingRequest, request)) return;
        chatAccounts[key] = result;
        if (!windowClosed)
        {
            // The initial check can complete synchronously while the banner is being drawn.
            DispatcherQueue.TryEnqueue(() => { UpdateStatusBanner(); StartGroupTurns(); });
        }
    }

    private void RefreshChatAccount(Conversation agent)
    {
        if (agent == selected && agent.Provider.UsesAccount() && chatAccounts.ContainsKey((agent.Target, agent.Provider)))
            _ = UpdateChatAccount((agent.Target, agent.Provider));
    }

    private async Task RequireChatAccount(Conversation agent, CancellationToken token)
    {
        var key = (agent.Target, agent.Provider);
        var state = CheckedChatAccount(agent.Provider, await CheckChatAccount(key, token));
        if (!chatAccounts.TryGetValue(key, out var current) || !current.Pending) chatAccounts[key] = state;
        if (!state.SignedIn) throw new PrivateComputerException(state.Text);
    }

    /// <summary>As on macOS: what keeps the selected agent from working right now, with the one action that fixes it.</summary>
    private void UpdateStatusBanner()
    {
        (string Text, string? Action)? banner = null;
        ChatAccountState? account = null;
        if (IsPrivate && PrivateComputerStarting) banner = (StartingComputerText, null);
        else if (selected is { } agent && !IsWorking(agent))
        {
            if (agent.Target == ConversationTarget.Private)
            {
                // Setup runs in the background after the agent is created; messages sent meanwhile wait for it.
                if (!PrivateComputer.IsConfigured && PrivateSetupRunning)
                    banner = (privateSetupStatus is { Length: > 0 } step ? $"Setting up the private computer: {step}" : "Setting up the private computer…", null);
                else if (!PrivateComputer.IsConfigured && privateSetupError is { } error) banner = ($"The private computer isn't set up: {error}", "Set up");
                else if (!PrivateComputer.IsConfigured) banner = ("Set up the private computer to chat.", "Set up");
                else if (agent.Provider == ModelProvider.OpenRouter && Secrets.ReadOpenRouter() is null) banner = ("Add your OpenRouter key to chat.", "Settings");
                else if ((account = GetChatAccountState(agent)) is { SignedIn: false }) banner = (account.Text, account.Action);
                else if (!privateScreenShown) banner = ("The computer is off. It starts with your next message.", "Turn on");
            }
            else if (agent.Target == ConversationTarget.ThisPc && ThisPcRunner.Missing(agent.ThisPcHarness) is { } missing)
                banner = (missing, null);
            else if (agent.Target == ConversationTarget.ThisPc && (account = GetChatAccountState(agent)) is { SignedIn: false })
                banner = (account.Text, account.Action);
            else if (agent.Target == ConversationTarget.Box && !BoxAccount.Connected) banner = ("Connect Simular Box to chat.", "Settings");
            else if (agent.Target == ConversationTarget.Box && BoxRunner.Missing(agent.ThisPcHarness) is { } boxMissing) banner = (boxMissing, null);
            else if (agent.Target == ConversationTarget.Box && (account = GetChatAccountState(agent)) is { SignedIn: false }) banner = (account.Text, account.Action);
            else if (agent.Target == ConversationTarget.Sai && client is null) banner = ("Connect your Sai account to chat.", "Settings");
            else if (agent.Target is ConversationTarget.ThisPc or ConversationTarget.Box && agent.Provider == ModelProvider.OpenRouter && Secrets.ReadOpenRouter() is null)
                banner = ("Add your OpenRouter key to chat.", "Settings");
        }
        SendButton.IsEnabled = !busy && HasDraft && (shownRoom is { } room
            ? groupStorageReady && room.Members.Any(member => member.Active)
            : storageReady && selected is not null && account is not { SignedIn: false });
        StatusBanner.Visibility = banner is null ? Visibility.Collapsed : Visibility.Visible;
        if (banner is not { } shown) return;
        StatusBannerText.Text = shown.Text;
        StatusBannerAction.Content = shown.Action;
        StatusBannerAction.Visibility = shown.Action is null ? Visibility.Collapsed : Visibility.Visible;
        StatusBannerAction.IsEnabled = !busy;
    }

    private async void StatusBannerClick(object sender, RoutedEventArgs e)
    {
        switch (StatusBannerAction.Content as string)
        {
            case "Set up": preferPrivate = true; NewAgent(sender, e); break;
            case "Turn on": ShowComputerPanel(); await StartPrivateScreen(); break;
            case "Settings": Accounts(sender, e); break;
            case "Sign in":
            case "Retry":
                if (selected is { } agent && GetChatAccountState(agent) is { Action: { } action })
                    await UpdateChatAccount((agent.Target, agent.Provider), signIn: action == "Sign in");
                break;
        }
    }

    /// <summary>
    /// Chats saved before steps recorded their tool kept only a line of text ("web snapshot", "Clicked (…)").
    /// Those become steps, so older conversations fold like new ones; status lines ("Claude Code · model") stay as they are.
    /// </summary>
    private static void UpgradeSteps(Conversation conversation)
    {
        foreach (var entry in conversation.Entries.Where(e => e.Role == "Activity" && e.Tool is null))
        {
            var text = entry.Text;
            if (text.Contains(" · ") || text.StartsWith("Starting", StringComparison.Ordinal) || text.StartsWith("Getting", StringComparison.Ordinal)
                || text.StartsWith("First use", StringComparison.Ordinal) || text.StartsWith("Private desktop ready", StringComparison.Ordinal)) continue;
            var lines = text.Split('\n');
            var failure = lines.Skip(1).FirstOrDefault(l => l.StartsWith("Failed", StringComparison.Ordinal) || l.StartsWith("Denied", StringComparison.Ordinal));
            bool desktop = lines[0].EndsWith("in the private desktop.", StringComparison.Ordinal) || lines[0].StartsWith("Opened the offline demo", StringComparison.Ordinal);
            entry.Tool = desktop ? "desktop" : "Bash";
            entry.Text = lines[0];
            if (!desktop) entry.Input = lines[0];
            entry.Failed = failure is not null;
            entry.Done = failure is null;
            if (failure is not null) entry.Output = failure;
        }
    }

    // ---- Jump to latest ---------------------------------------------------------------------------

    private void InitializeChatExtras()
    {
        Transcript.ViewChanged += (_, _) =>
            JumpButton.Visibility = Transcript.ScrollableHeight - Transcript.VerticalOffset > 240 ? Visibility.Visible : Visibility.Collapsed;
        // As on macOS, an awake Box's screen stays live while you look at it, not only during a turn.
        var boxScreen = DispatcherQueue.CreateTimer();
        boxScreen.Interval = TimeSpan.FromSeconds(5);
        boxScreen.Tick += async (_, _) =>
        {
            if (!IsBox || !panelOpen || busy || boxState != "Running" || IsWorking(selected)) return;
            if (selected is not { } owner || BoxRunner.Client() is not { } box) return;
            var kind = ScreenKindFor(owner)!;
            try { if (await box.Screenshot(owner.BoxName) is { } png && selected == owner) await ShowPrivateScreen(png, kind); }
            catch (Exception error) when (error is BoxException or TaskCanceledException or HttpRequestException) { }
        };
        boxScreen.Start();
        // The sidebar's inference badges follow Ollama (installed models, running or not).
        var badges = DispatcherQueue.CreateTimer();
        badges.Interval = TimeSpan.FromSeconds(60);
        badges.Tick += (_, _) => UpdateBadges();
        badges.Start();
    }

    private void JumpToLatest(object sender, RoutedEventArgs e) => Transcript.ChangeView(null, Transcript.ScrollableHeight, null, false);
}
