using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Windows.System;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private GroupMember[] groupMentionMembers = [];
    private bool groupMentionHasExactMatch;
    private bool groupMentionSelectionMoved;

    private void RefreshGroupMentions()
    {
        if (GroupMentionPicker is null) return;
        if (shownRoom?.MentionSuggestions(Composer.Text) is not { } mention)
        {
            HideGroupMentions();
            return;
        }

        groupMentionMembers = mention.Members;
        groupMentionHasExactMatch = mention.Members.Any(member =>
            string.Equals(member.Handle, mention.Query, StringComparison.OrdinalIgnoreCase));
        groupMentionSelectionMoved = false;
        GroupMentionPicker.ItemsSource = mention.Members.Select(member =>
            $"{member.Session.Name} (@{member.Handle})").ToArray();
        GroupMentionPicker.SelectedIndex = groupMentionHasExactMatch ? -1 : 0;
        GroupMentionPicker.Visibility = Visibility.Visible;
    }

    private void HideGroupMentions()
    {
        groupMentionMembers = [];
        GroupMentionPicker.ItemsSource = null;
        GroupMentionPicker.Visibility = Visibility.Collapsed;
    }

    private bool HandleGroupMentionKey(KeyRoutedEventArgs e)
    {
        if (GroupMentionPicker.Visibility != Visibility.Visible || Composer.SelectionLength != 0
            || Composer.SelectionStart != Composer.Text.Length
            || Microsoft.UI.Input.InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift)
                .HasFlag(global::Windows.UI.Core.CoreVirtualKeyStates.Down)) return false;

        switch (e.Key)
        {
            case VirtualKey.Escape:
                HideGroupMentions();
                break;
            case VirtualKey.Up:
            case VirtualKey.Down:
                int direction = e.Key == VirtualKey.Up ? -1 : 1;
                int index = GroupMentionPicker.SelectedIndex;
                int next = index < 0
                    ? (direction > 0 ? 0 : groupMentionMembers.Length - 1)
                    : Math.Clamp(index + direction, 0, groupMentionMembers.Length - 1);
                groupMentionSelectionMoved = true;
                GroupMentionPicker.SelectedIndex = next;
                GroupMentionPicker.ScrollIntoView(GroupMentionPicker.SelectedItem);
                break;
            case VirtualKey.Tab or VirtualKey.Enter when groupMentionSelectionMoved || !groupMentionHasExactMatch:
                if (!e.KeyStatus.WasKeyDown)
                    CompleteGroupMention(groupMentionMembers[Math.Max(0, GroupMentionPicker.SelectedIndex)]);
                break;
            default:
                return false;
        }
        return e.Handled = true;
    }

    private void GroupMentionClicked(object sender, ItemClickEventArgs e)
    {
        int index = GroupMentionPicker.Items.IndexOf(e.ClickedItem);
        if (index >= 0 && index < groupMentionMembers.Length) CompleteGroupMention(groupMentionMembers[index]);
    }

    private void CompleteGroupMention(GroupMember member)
    {
        if (shownRoom?.MentionSuggestions(Composer.Text) is not { } mention || !mention.Members.Contains(member)) return;
        Composer.Text = Composer.Text[..mention.Start] + $"@{member.Handle} ";
        Composer.Focus(FocusState.Programmatic);
        Composer.Select(Composer.Text.Length, 0);
    }
}
