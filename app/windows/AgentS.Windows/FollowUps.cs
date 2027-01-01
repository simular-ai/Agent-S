using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

/// <summary>
/// Follow-ups sent while a turn runs, as on macOS: they wait above the composer ("Next turn") and are
/// sent when the turn ends. A failed or stopped turn pauses them ("Send next"); "Stop & send" stops the
/// current turn and sends that follow-up as soon as the stop is confirmed. Agents sharing a computer
/// wait for it to become available ("Waiting for …").
/// </summary>
public sealed partial class MainWindow
{
    private sealed record FollowUp(string Id, string Text);
    private sealed class FollowUpQueue
    {
        public List<FollowUp> Items { get; } = [];
        public bool Paused { get; set; }
        /// <summary>The follow-up "Stop & send" chose; it goes once the turn has stopped.</summary>
        public string? Forced { get; set; }
    }
    private readonly Dictionary<Conversation, FollowUpQueue> followUps = [];

    private FollowUpQueue QueueFor(Conversation owner) =>
        followUps.TryGetValue(owner, out var queue) ? queue : followUps[owner] = new FollowUpQueue();

    private void Enqueue(Conversation owner, string text)
    {
        QueueFor(owner).Items.Add(new FollowUp(Guid.NewGuid().ToString("N"), text));
        RenderQueue();
    }

    /// <summary>After a turn: a forced follow-up goes regardless; otherwise the next one only after success.</summary>
    private async Task ContinueQueue(Conversation owner, bool succeeded)
    {
        var queue = QueueFor(owner);
        FollowUp? next = null;
        if (queue.Forced is { } forced && queue.Items.FirstOrDefault(i => i.Id == forced) is { } chosen)
        { next = chosen; queue.Forced = null; queue.Paused = false; }
        else if (queue.Items.Count > 0)
        {
            if (succeeded && !queue.Paused) next = queue.Items[0];
            else queue.Paused = true;
        }
        queue.Forced = null;
        RenderQueue();
        if (next is not null && Blocking(owner) is null)
        {
            if (!CanRun(owner)) { queue.Paused = true; RenderQueue(); }
            else
            {
                queue.Items.Remove(next);
                RenderQueue();
                _ = RunTurn(owner, next.Text);
            }
        }
        // Messages that waited for this computer (or any other that is free) go next.
        StartWaiting();
        await Task.CompletedTask;
    }

    private void RegisterSteering(Conversation owner, HarnessSteering steering)
    {
        if (TurnOf(owner) is not { } current) return;
        current.Steer = steering.Send;
        if (selected == owner) RenderQueue();
    }

    private async Task SendSteering(Conversation owner, FollowUp item)
    {
        if (TurnOf(owner) is not { StopRequested: false, Stopped: false, SendingSteering: false, Steer: { } send } current) return;
        var queue = QueueFor(owner);
        if (queue.Forced is not null || !queue.Items.Remove(item)) return;
        current.SendingSteering = true;
        RenderQueue();
        try
        {
            if (await send(item.Text, current.Cancellation.Token))
            {
                if (!windowClosed)
                {
                    Add(owner, new ChatEntry { Role = "You", Text = item.Text });
                    await Persist();
                }
            }
            else if (!windowClosed)
            {
                // The server declined the instruction. Keep it available for the next turn.
                current.Steer = null;
                queue.Items.Insert(0, item);
                queue.Paused = TurnOf(owner) != current;
                Show("The current turn could not accept the instruction. It is still queued.", false);
            }
        }
        catch (Exception error) when (error is PrivateComputerException or IOException or OperationCanceledException or ObjectDisposedException)
        {
            // The server might already have received it. Replaying it could duplicate the instruction.
            if (!windowClosed) Show("Could not confirm delivery to the current turn. Check its reply before resending.");
        }
        finally
        {
            current.SendingSteering = false;
            if (!windowClosed) RenderQueue();
        }
    }

    private void StopAndSend(Conversation owner, FollowUp item)
    {
        var queue = QueueFor(owner);
        queue.Forced = item.Id;
        RenderQueue();
        if (IsWorking(owner)) RequestStop(owner);
    }

    private async void SendNext(Conversation owner)
    {
        var queue = QueueFor(owner);
        if (Blocking(owner) is not null || queue.Items.Count == 0) return;
        if (owner.Target == ConversationTarget.Private && !PrivateComputer.IsConfigured && PrivateSetupRunning) return;
        if (!CanRun(owner))
        {
            queue.Paused = true;
            RenderQueue();
            return;
        }
        queue.Paused = false;
        var next = queue.Items[0];
        queue.Items.RemoveAt(0);
        RenderQueue();
        await RunTurn(owner, next.Text);
    }

    /// <summary>The selected agent's follow-ups, above the composer.</summary>
    private void RenderQueue()
    {
        QueueStrip.Children.Clear();
        if (selected is not { } owner || !followUps.TryGetValue(owner, out var queue) || queue.Items.Count == 0)
        { QueueStrip.Visibility = Visibility.Collapsed; return; }
        QueueStrip.Visibility = Visibility.Visible;
        for (var index = 0; index < queue.Items.Count; index++)
        {
            var item = queue.Items[index];
            bool mine = IsWorking(owner);
            string status = queue.Forced == item.Id ? "Stopping…"
                : mine ? "Next turn"
                : Blocking(owner) is { Owner: var other } ? $"Waiting for {other.Name}"
                : queue.Paused ? "Paused" : "Next turn";
            var grid = new Grid { ColumnSpacing = 10 };
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var text = new StackPanel { Spacing = 1, VerticalAlignment = VerticalAlignment.Center };
            text.Children.Add(new TextBlock { Text = item.Text.ReplaceLineEndings(" "), TextTrimming = TextTrimming.CharacterEllipsis, MaxLines = 1 });
            text.Children.Add(new TextBlock { Text = status, FontSize = 12, Foreground = Theme("MutedText") });
            grid.Children.Add(text);
            var actions = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
            if (mine && queue.Forced is null)
            {
                if (TurnOf(owner) is { StopRequested: false, Stopped: false, SendingSteering: false, Steer: not null })
                {
                    var steer = new Button { Content = "Send now", Padding = new Thickness(10, 4, 10, 4) };
                    Microsoft.UI.Xaml.Automation.AutomationProperties.SetAutomationId(steer, "SendSteering");
                    ToolTipService.SetToolTip(steer, "Send this instruction to the current turn");
                    steer.Click += async (_, _) => await SendSteering(owner, item);
                    actions.Children.Add(steer);
                }
                var force = new Button { Content = "Stop & send", Padding = new Thickness(10, 4, 10, 4) };
                ToolTipService.SetToolTip(force, "Stop this turn and send this follow-up once it has stopped");
                force.Click += (_, _) => StopAndSend(owner, item);
                actions.Children.Add(force);
            }
            if (!IsWorking(owner) && queue.Paused && index == 0)
            {
                var sendNext = new Button { Content = "Send next", Padding = new Thickness(10, 4, 10, 4) };
                sendNext.Click += (_, _) => SendNext(owner);
                actions.Children.Add(sendNext);
            }
            Grid.SetColumn(actions, 1); grid.Children.Add(actions);
            var remove = new Button { Content = new FontIcon { Glyph = "", FontSize = 10 }, Padding = new Thickness(8), Background = new Microsoft.UI.Xaml.Media.SolidColorBrush(Microsoft.UI.Colors.Transparent), BorderThickness = new Thickness(0) };
            ToolTipService.SetToolTip(remove, "Remove this follow-up");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(remove, "Remove this follow-up");
            remove.Click += (_, _) =>
            {
                queue.Items.Remove(item);
                if (queue.Forced == item.Id) queue.Forced = null;
                if (queue.Items.Count == 0) queue.Paused = false;
                RenderQueue();
            };
            Grid.SetColumn(remove, 2); grid.Children.Add(remove);
            QueueStrip.Children.Add(new Border
            {
                Child = grid, CornerRadius = new CornerRadius(14), Padding = new Thickness(14, 8, 6, 8),
                Background = Theme("ChipBackground"), MaxWidth = 760,
            });
        }
    }
}
