using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

/// <summary>
/// "Ask for approval" or "Auto approve", per agent, as on macOS. This PC: ask before each action. Box and the
/// Private computer: confirm before a task starts. Sai: a new task runs autonomously or asks in Sai.
/// </summary>
public sealed partial class MainWindow
{
    private static bool AutoApproves(Conversation owner) => owner.AutoApprove ?? HarnessRules.AutoApprovesByDefault(owner.Target);

    private static string ApprovalScope(Conversation owner) => owner.Target switch
    {
        ConversationTarget.Private => "Controls whether to confirm before starting a run on the Private computer.",
        ConversationTarget.Sai => "Applies when a new Sai task starts.",
        ConversationTarget.Box => "Controls whether to confirm before starting a task.",
        _ => "Controls whether to ask before actions on this PC.",
    };

    private void UpdateApproval()
    {
        ApprovalButton.Visibility = selected is null ? Visibility.Collapsed : Visibility.Visible;
        if (selected is not { } owner) return;
        bool auto = AutoApproves(owner);
        ApprovalText.Text = auto ? "Auto approve" : "Ask for approval";
        ApprovalIcon.Glyph = auto ? "\uE73E" : "\uEA18"; // checkmark, shield
        ApprovalButton.IsEnabled = TurnOf(owner)?.StopRequested != true;
        ToolTipService.SetToolTip(ApprovalButton, $"{ApprovalText.Text}\n{ApprovalScope(owner)}");
    }

    private void OpenApprovalMenu(object sender, RoutedEventArgs e)
    {
        if (selected is not { } owner) return;
        var menu = new MenuFlyout();
        foreach (var (title, auto) in new[] { ("Ask for approval", false), ("Auto approve", true) })
        {
            var item = new ToggleMenuFlyoutItem { Text = title, IsChecked = AutoApproves(owner) == auto };
            item.Click += async (_, _) => await SetAutoApprove(owner, auto);
            menu.Items.Add(item);
        }
        menu.Items.Add(new MenuFlyoutSeparator());
        menu.Items.Add(new MenuFlyoutItem { Text = ApprovalScope(owner), IsEnabled = false });
        menu.ShowAt(ApprovalButton);
    }

    private async Task SetAutoApprove(Conversation owner, bool enabled)
    {
        owner.AutoApprove = enabled;
        if (!enabled && TurnOf(owner) is { } current) current.ApproveRest = false;
        // As on macOS, turning it on answers what this agent is waiting on.
        if (enabled)
            foreach (var entry in owner.Entries.Where(e => e.LocalAnswer is not null && !e.Answered).ToArray())
                AnswerLocal(entry, true, "Allowed: auto approve is on.");
        UpdateApproval();
        await Persist();
    }

    /// <summary>Box and Private turns: asks before the task starts, unless the agent auto approves.</summary>
    private Task<bool> ApproveTaskStart(Conversation owner, string question, CancellationToken cancellation)
    {
        if (AutoApproves(owner)) return Task.FromResult(true);
        var answer = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var registration = cancellation.Register(() => answer.TrySetResult(false));
        _ = answer.Task.ContinueWith(_ => registration.Dispose(), TaskScheduler.Default);
        var entry = new ChatEntry { Role = "Needs you", Text = question, StartsTask = true };
        entry.LocalAnswer = allowed => answer.TrySetResult(allowed);
        Add(owner, entry);
        return answer.Task;
    }
}
