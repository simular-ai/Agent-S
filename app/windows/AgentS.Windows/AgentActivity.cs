using AgentS.Core;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;

namespace AgentS.Windows;

/// <summary>
/// The floating "Agent Activity" window for This PC agents (macOS's MacTurnPanel): a small copy of the chat that
/// stays on top of the PC's apps while the agent works in them. It shows the same conversation as the main chat,
/// drawn by the same code (see ChatSurface): messages, folded tool steps, approvals with Allow / Allow for this
/// task / Deny, and "Working…" under the newest row. The header has the agent (opens the full chat),
/// Take over (pause before its next action) and Stop; the composer sends a message, or a follow-up while it works.
/// It opens on its own when a This PC turn works in an app or needs approval, and closes when that turn ends
/// (bringing the chat back), unless the person opened it with the button or is typing in it.
/// </summary>
public sealed partial class MainWindow
{
    private Window? activityWindow;
    private Conversation? activityOwner;
    /// <summary>Opened with the button (or the person typed in it): stays after the turn ends.</summary>
    private bool activityManual;
    private bool activityVisible, activityFocused, activityComposerFocused, activityClosesWithApp;
    private TextBlock? activityName, activityComposerStatus;
    private Button? activityTakeOver, activityStop;
    private Border? activityWorking;
    private TextBox? activityComposer;

    /// <summary>Take over: the agent's next action on this PC waits until the person resumes.</summary>
    private bool pcPaused;
    private bool PcComposerEditing => activityVisible && activityFocused && activityComposerFocused
        && TurnOf(activityOwner) is { StopRequested: false };
    private bool PcActionsPaused => pcPaused || PcComposerEditing;
    private TaskCompletionSource pcPauseChanged = NewResume();

    private void ActivityPauseChanged()
    {
        var changed = pcPauseChanged;
        pcPauseChanged = NewResume();
        changed.TrySetResult();
        RefreshActivity();
    }
    private static TaskCompletionSource NewResume() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    private void SetPcPaused(bool paused)
    {
        if (pcPaused == paused) return;
        pcPaused = paused;
        ActivityPauseChanged();
    }

    /// <summary>Waits before the next action while the person takes over or edits in the floating chat.</summary>
    private async Task WaitWhilePaused(AgentTurn turn, CancellationToken cancellation)
    {
        var canceled = Task.Delay(Timeout.Infinite, cancellation);
        while (PcActionsPaused && !turn.StopRequested && TurnOf(turn.Owner) == turn && !cancellation.IsCancellationRequested)
            await Task.WhenAny(pcPauseChanged.Task, canceled);
    }

    /// <summary>The chat header's "Show floating chat" button (This PC agents).</summary>
    private void ShowFloatingChat(object sender, RoutedEventArgs e)
    {
        if (selected is not { Target: ConversationTarget.ThisPc } owner) return;
        ShowActivity(owner, manual: true);
        // Reveal the desktop: the chat steps aside so the person can watch the agent work in other apps.
        MinimizeChatForFloatingActivity();
    }

    /// <summary>
    /// Minimizes the main window so the floating chat sits over the desktop. The floating window keeps the
    /// conversation, approvals and Stop; opening the chat (its header or the taskbar) restores the window.
    /// </summary>
    private void MinimizeChatForFloatingActivity()
    {
        if (AppWindow.Presenter is OverlappedPresenter { State: not OverlappedPresenterState.Minimized } presenter)
            presenter.Minimize();
    }

    /// <summary>Brings the main window back after it stepped aside for the floating chat.</summary>
    private void RestoreChatAfterFloatingActivity()
    {
        if (AppWindow.Presenter is OverlappedPresenter { State: OverlappedPresenterState.Minimized } presenter)
            presenter.Restore();
    }

    /// <summary>Opens the window for <paramref name="owner"/>. Automatic openings come from app work or approvals.</summary>
    private void ShowActivity(Conversation owner, bool manual)
    {
        if (owner.Target != ConversationTarget.ThisPc) return;
        activityWindow ??= MakeActivityWindow();
        if (activityOwner != owner)
        {
            activityOwner = owner;
            if (activityComposer is not null) activityComposer.Text = "";
            Redraw(activityChat!);
        }
        activityManual |= manual;
        RefreshActivity();
        if (!activityVisible)
        {
            // Shown without taking the keyboard from the app the agent (or the person) is using.
            activityWindow.AppWindow.Show(activateWindow: manual);
            activityVisible = true;
            ActivityPauseChanged();
            ScrollChatToEnd(activityChat!);
        }
        else if (manual) activityWindow.Activate();
    }

    /// <summary>A This PC turn ended: close an automatic window and bring the chat back, as on macOS.</summary>
    private void ActivityTurnEnded(Conversation owner)
    {
        SetPcPaused(false);
        if (activityOwner != owner || activityWindow is null) return;
        bool typing = activityFocused || !string.IsNullOrWhiteSpace(activityComposer?.Text);
        if (activityManual || typing) { activityManual = true; RefreshActivity(); return; }
        bool wasVisible = activityVisible;
        HideActivity();
        if (wasVisible) OpenChat(owner);
    }

    private void HideActivity()
    {
        if (activityWindow is null || !activityVisible) return;
        activityWindow.AppWindow.Hide();
        activityVisible = false; activityManual = false; activityFocused = false;
        ActivityPauseChanged();
        // The chat comes back when the floating window closes; it stepped aside to show the desktop.
        RestoreChatAfterFloatingActivity();
    }

    private void OpenChat(Conversation owner)
    {
        if (!conversations.Contains(owner))
        {
            var room = groupRooms.FirstOrDefault(candidate => candidate.Members.Any(member => member.Session == owner));
            if (room is not null) OpenGroupRoom(room);
            return;
        }
        Select(owner);
        if (AppWindow.Presenter is OverlappedPresenter { State: OverlappedPresenterState.Minimized } presenter) presenter.Restore();
        Activate();
    }

    private Window MakeActivityWindow()
    {
        var window = new Window { Title = "Agent Activity" };
        var icon = Path.Combine(AppContext.BaseDirectory, "Assets", AppIdentity.IconFile);
        if (File.Exists(icon)) window.AppWindow.SetIcon(icon);
        if (window.AppWindow.Presenter is OverlappedPresenter presenter)
        {
            presenter.IsAlwaysOnTop = true;
            presenter.IsMaximizable = false;
            presenter.IsMinimizable = false;
        }
        window.AppWindow.IsShownInSwitchers = false;
        // A little larger than macOS's 388 x 354 panel, since it holds the whole chat; bottom-right of the main window's screen.
        double scale = Content.XamlRoot?.RasterizationScale ?? 1.0;
        var display = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary);
        var area = display.WorkArea;
        int width = Math.Min((int)(420 * scale), area.Width);
        int height = Math.Min((int)(520 * scale), area.Height);
        int inset = (int)(18 * scale);
        window.AppWindow.MoveAndResize(new global::Windows.Graphics.RectInt32(
            area.X + Math.Max(0, area.Width - width - inset),
            area.Y + Math.Max(0, area.Height - height - inset), width, height), display);
        // Closing hides it; it comes back with the next app work or the button. It closes for good with the main window.
        window.AppWindow.Closing += (_, args) => { if (!activityClosesWithApp) { args.Cancel = true; HideActivity(); } };
        Closed += (_, _) => { activityClosesWithApp = true; window.Close(); };
        window.Activated += (_, args) =>
        {
            activityFocused = args.WindowActivationState != WindowActivationState.Deactivated;
            ActivityPauseChanged();
        };
        window.Content = BuildActivityContent();
        return window;
    }

    private FrameworkElement BuildActivityContent()
    {
        var root = new Grid { Background = Theme("ChatBackground"), RequestedTheme = (Content as FrameworkElement)?.ActualTheme ?? ElementTheme.Default };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        // ---- Header: the agent (opens the chat), Take over and Stop ----
        var header = new Grid { Padding = new Thickness(12), ColumnSpacing = 8, BorderBrush = Theme("DividerBrush"), BorderThickness = new Thickness(0, 0, 0, 1) };
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var nameLine = new Grid { ColumnSpacing = 4 };
        nameLine.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        nameLine.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        activityName = new TextBlock { FontWeight = Microsoft.UI.Text.FontWeights.SemiBold, FontSize = 15, TextTrimming = TextTrimming.CharacterEllipsis };
        var openIcon = new FontIcon { Glyph = "", FontSize = 10, Opacity = 0.5, VerticalAlignment = VerticalAlignment.Center };
        Grid.SetColumn(activityName, 1);
        nameLine.Children.Add(openIcon);
        nameLine.Children.Add(activityName);
        var open = new Button
        {
            Content = nameLine, Background = new SolidColorBrush(Microsoft.UI.Colors.Transparent),
            BorderThickness = new Thickness(0), Padding = new Thickness(0),
            HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Stretch,
        };
        ToolTipService.SetToolTip(open, "Open the full conversation");
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetAutomationId(open, "ActivityOpenChat");
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(open, "Open the full conversation");
        open.Click += (_, _) => { if (activityOwner is { } owner) OpenChat(owner); };
        activityTakeOver = Accent(new Button { Content = "Take over" });
        activityTakeOver.Click += (_, _) => SetPcPaused(!pcPaused);
        activityStop = new Button { Content = "Stop" };
        activityStop.Click += (_, _) => { if (activityOwner is { } owner && IsWorking(owner)) RequestStop(owner); };
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetAutomationId(activityTakeOver, "ActivityTakeOver");
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetAutomationId(activityStop, "ActivityStop");
        Grid.SetColumn(activityTakeOver, 1); Grid.SetColumn(activityStop, 2);
        header.Children.Add(open); header.Children.Add(activityTakeOver); header.Children.Add(activityStop);

        // ---- The conversation, as in the main chat, with "Working…" under the newest row ----
        var messages = new StackPanel { Spacing = 14 };
        activityWorking = new Border
        {
            Visibility = Visibility.Collapsed, HorizontalAlignment = HorizontalAlignment.Left, CornerRadius = new CornerRadius(16),
            Padding = new Thickness(12, 7, 12, 7), Background = Theme("ChipBackground"),
        };
        var working = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        working.Children.Add(new ProgressRing { Width = 14, Height = 14, IsActive = true });
        working.Children.Add(new TextBlock { Text = "Working…", FontSize = 13, Foreground = Theme("MutedText") });
        activityWorking.Child = working;
        var transcript = new StackPanel { Spacing = 14, Padding = new Thickness(14, 12, 14, 12) };
        transcript.Children.Add(messages); transcript.Children.Add(activityWorking);
        var scroll = new ScrollViewer
        {
            Content = transcript, HorizontalContentAlignment = HorizontalAlignment.Stretch,
            HorizontalScrollMode = ScrollMode.Disabled, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
        };
        Grid.SetRow(scroll, 1);
        activityChat = new ChatSurface(messages, scroll, () => activityOwner, compact: true);

        // ---- Composer: a message, or a follow-up while the agent works ----
        var composer = new Grid { Padding = new Thickness(12, 8, 12, 12), ColumnSpacing = 8, BorderBrush = Theme("DividerBrush"), BorderThickness = new Thickness(0, 1, 0, 0) };
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        composer.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        composer.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        activityComposerStatus = new TextBlock
        {
            FontSize = 12, TextWrapping = TextWrapping.Wrap,
            Foreground = Theme("MutedText"), Margin = new Thickness(0, 4, 0, 0), Visibility = Visibility.Collapsed,
        };
        Grid.SetRow(activityComposerStatus, 1);
        Grid.SetColumnSpan(activityComposerStatus, 2);
        composer.Children.Add(activityComposerStatus);
        activityComposer = new TextBox { AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MaxHeight = 96 };
        activityComposer.Paste += async (sender, e) =>
        {
            var owner = activityOwner;
            await PasteComposerLinks((TextBox)sender, e, global::Windows.ApplicationModel.DataTransfer.Clipboard.GetContent(),
                () => activityOwner == owner);
        };
        activityComposer.GotFocus += (_, _) => { activityComposerFocused = true; ActivityPauseChanged(); };
        activityComposer.LostFocus += (_, _) => { activityComposerFocused = false; ActivityPauseChanged(); };
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(activityComposer, "Message");
        var send = new Button { Content = new FontIcon { Glyph = "", FontSize = 14 } };
        ToolTipService.SetToolTip(send, "Send (Enter)");
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(send, "Send");
        void Submit()
        {
            if (activityOwner is not { } owner || activityComposer.Text.Trim() is not { Length: > 0 } text) return;
            if (Blocking(owner) is null && !CanRun(owner))
            {
                if (owner.Provider.UsesAccount()) OpenChat(owner);
                return;
            }
            activityComposer.Text = "";
            send.Focus(FocusState.Programmatic);
            if (Blocking(owner) is not null) Enqueue(owner, text);
            else _ = RunTurn(owner, text);
            RefreshActivity();
        }
        send.Click += (_, _) => Submit();
        activityComposer.PreviewKeyDown += (_, args) =>
        {
            bool shift = Microsoft.UI.Input.InputKeyboardSource.GetKeyStateForCurrentThread(global::Windows.System.VirtualKey.Shift).HasFlag(global::Windows.UI.Core.CoreVirtualKeyStates.Down);
            if (args.Key == global::Windows.System.VirtualKey.Enter && !shift)
            {
                args.Handled = true;
                if (!args.KeyStatus.WasKeyDown) Submit();
            }
        };
        Grid.SetColumn(send, 1);
        composer.Children.Add(activityComposer); composer.Children.Add(send);
        Grid.SetRow(composer, 2);

        root.Children.Add(header); root.Children.Add(scroll); root.Children.Add(composer);
        return root;
    }

    /// <summary>Updates the controls, inline progress and composer for the current conversation.</summary>
    private void RefreshActivity()
    {
        if (activityWindow is null || activityOwner is not { } owner || activityName is null || activityChat is not { } surface) return;
        bool working = IsWorking(owner);
        bool needsYou = owner.Entries.Any(e => e.LocalAnswer is not null && !e.Answered);
        activityName.Text = owner.Name;
        string status = working && TurnOf(owner)!.StopRequested ? "Stopping the current turn…"
            : PcComposerEditing ? "PC actions pause while you type." : "";
        activityComposerStatus!.Text = status;
        activityComposerStatus.Visibility = status.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        activityTakeOver!.Content = pcPaused ? "Resume" : "Take over";
        ToolTipService.SetToolTip(activityTakeOver, pcPaused ? "Resume this agent's actions on this PC" : "Pause before this agent's next action on this PC");
        activityTakeOver.IsEnabled = activityStop!.IsEnabled = working && TurnOf(owner)?.StopRequested != true;
        // As the main chat: "Working…" under the newest row while this agent's turn runs, not while it waits for you.
        var showWorking = working && TurnOf(owner)?.StopRequested != true && !needsYou && !PcActionsPaused && surface.OpenGroup is null ? Visibility.Visible : Visibility.Collapsed;
        if (activityWorking!.Visibility != showWorking)
        {
            bool following = surface.Following;
            activityWorking.Visibility = showWorking;
            if (following) ScrollChatToEnd(surface);
        }
        activityComposer!.PlaceholderText = working ? "Queue a follow-up…" : $"Ask {owner.Name} to do something on this PC…";
    }

    /// <summary>Answers a This PC approval from either view; both show the result.</summary>
    private void AnswerLocal(ChatEntry entry, bool allowed, string note, bool rest = false)
    {
        if (entry.Answered || entry.LocalAnswer is not { } answer) return;
        entry.Answered = true;
        if (rest && turns.Keys.FirstOrDefault(c => c.Entries.Contains(entry)) is { } entryOwner && TurnOf(entryOwner) is { } turn) turn.ApproveRest = true;
        answer(allowed);
        entry.Text += "\n" + note;
        foreach (var surface in Surfaces)
            if (surface.Approvals.TryGetValue(entry.Id, out var controls)) SetButtonsEnabled(controls, false);
        Change(entry);
        RefreshActivity();
    }
}
