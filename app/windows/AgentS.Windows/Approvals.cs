using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

/// <summary>
/// "Ask for approval" or "Auto approve", per agent, as on macOS. This PC: ask before each action. Box and the
/// Private computer: confirm before a task starts. Sai: a new task runs autonomously or asks in Sai. A group
/// chat sets the same choice once for the whole room, as macOS's group header does.
/// </summary>
public sealed partial class MainWindow
{
    private bool AutoApproves(Conversation owner) =>
        GroupApproval(owner) ?? owner.AutoApprove ?? HarnessRules.AutoApprovesByDefault(owner.Target);

    /// <summary>A group room decides its members' runs; elsewhere the agent's own setting applies.</summary>
    private bool? GroupApproval(Conversation owner) =>
        groupRooms.FirstOrDefault(room => room.Members.Any(member => member.Session == owner))?.AutoApprovesFor(owner);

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

    /// <summary>The room's setting when neither option is checked, as on macOS: it varies by computer.</summary>
    private static string GroupApprovalTitle(GroupRoom room) => room.ApprovalSelection switch
    {
        true => "Auto approve",
        false => "Ask for approval",
        null => "Approvals",
    };

    private static string GroupApprovalScope(GroupRoom room) => room.ApprovalSelection is null
        ? "Sandbox runs start automatically. Other computers ask for approval."
        : "Applies to new agent runs in this group.";

    private void UpdateGroupApproval()
    {
        if (shownRoom is not { } room) return;
        bool auto = room.ApprovalSelection == true;
        GroupApprovalText.Text = GroupApprovalTitle(room);
        GroupApprovalIcon.Glyph = auto ? "\uE73E" : "\uEA18"; // checkmark, shield
        ToolTipService.SetToolTip(GroupApprovalButton, $"{GroupApprovalText.Text}\n{GroupApprovalScope(room)}");
    }

    private void OpenGroupApprovalMenu(object sender, RoutedEventArgs e)
    {
        if (shownRoom is not { } room) return;
        var menu = new MenuFlyout();
        foreach (var (title, auto) in new[] { ("Ask for approval", false), ("Auto approve", true) })
        {
            var item = new ToggleMenuFlyoutItem { Text = title, IsChecked = room.ApprovalSelection == auto };
            item.Click += async (_, _) => await SetGroupAutoApprove(room, auto);
            menu.Items.Add(item);
        }
        menu.Items.Add(new MenuFlyoutSeparator());
        menu.Items.Add(new MenuFlyoutItem { Text = GroupApprovalScope(room), IsEnabled = false });
        menu.ShowAt(GroupApprovalButton);
    }

    /// <summary>Applies to every member's next run, and answers the runs already waiting, as on macOS.</summary>
    private async Task SetGroupAutoApprove(GroupRoom room, bool enabled)
    {
        room.AutoApproveActions = enabled;
        room.AskBeforeSandboxRuns = !enabled;
        foreach (var owner in room.Members.Select(member => member.Session))
        {
            if (!enabled && TurnOf(owner) is { } running) running.ApproveRest = false;
            // As on macOS, turning it on answers what this room's agents are waiting on.
            if (enabled)
                foreach (var entry in owner.Entries.Where(entry => entry.LocalAnswer is not null && !entry.Answered).ToArray())
                    AnswerLocal(entry, true, "Allowed: auto approve is on.");
        }
        if (!await SaveGroupRooms()) return;
        UpdateGroupApproval();
        if (shownRoom == room) RedrawGroupRoom();
    }
}
