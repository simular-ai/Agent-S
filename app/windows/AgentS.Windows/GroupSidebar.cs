using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private readonly Dictionary<GroupRoom, ToggleButton> groupSidebarTabs = [];
    private readonly Dictionary<string, BitmapImage> groupComputerImages = [];
    private readonly Dictionary<string, Image> groupScreenPreviews = [];
    private ToggleButton? directSidebarTab;
    private string? expandedGroupComputer;

    private ToggleButton CurrentDirectSidebarTab() => TasksTab.IsChecked == true ? TasksTab
        : MemoryTab.IsChecked == true ? MemoryTab : FilesTab.IsChecked == true ? FilesTab : ComputerTab;

    private void OpenGroupContext(object sender, RoutedEventArgs e) => OpenSidebar(GroupContextTab);
    private void OpenGroupActions(object sender, RoutedEventArgs e) => OpenSidebar(GroupActionsTab);

    private static string GroupComputerKey(Conversation owner) => owner.Target == ConversationTarget.Sai
        ? "sai:" + owner.ComputerId : ScreenKindForGroup(owner);

    private static string ScreenKindForGroup(Conversation owner) => owner.Target switch
    {
        ConversationTarget.Private => "private",
        ConversationTarget.ThisPc => "pc",
        _ => "box:" + (owner.BoxName ?? "").Trim(),
    };

    private bool WatchingGroupComputer(Conversation owner) => panelOpen && ComputerTab.IsChecked == true
        && shownRoom is { } room && room.Members.Any(member => member.Active && member.Session == owner);

    private bool ShowingGroupActions => panelOpen && shownRoom is not null && GroupActionsTab.IsChecked == true;

    private void RenderGroupSidebar()
    {
        if (shownRoom is not { } room) return;
        GroupSidebarSections.Children.Clear();
        groupScreenPreviews.Clear();
        if (TasksTab.IsChecked == true) RenderGroupTasks(room);
        else if (MemoryTab.IsChecked == true) RenderGroupMemory(room);
        else if (GroupContextTab.IsChecked == true) RenderGroupContext();
        else if (GroupActionsTab.IsChecked == true) RenderGroupActions(room);
        else RenderGroupComputers(room);
    }

    private void RenderGroupComputers(GroupRoom room)
    {
        GroupSidebarSections.Children.Add(GroupSidebarTitle("Group computers"));
        var groups = room.Members.Where(member => member.Active)
            .GroupBy(member => GroupComputerKey(member.Session), StringComparer.OrdinalIgnoreCase).ToArray();
        if (groups.Length == 0) GroupSidebarSections.Children.Add(Muted("No group computers. Add an agent in Manage members."));
        if (expandedGroupComputer is { } expanded && groups.Any(group => group.Key == expanded))
        {
            var back = new Button { Content = "Back to group computers" };
            back.Click += (_, _) => { expandedGroupComputer = null; RenderGroupSidebar(); };
            GroupSidebarSections.Children.Add(back);
            groups = groups.Where(group => group.Key == expanded).ToArray();
        }
        else expandedGroupComputer = null;

        foreach (var group in groups)
        {
            var owner = group.First().Session;
            var name = owner.Target switch
            {
                ConversationTarget.ThisPc => "This PC",
                ConversationTarget.Private => "Private computer",
                ConversationTarget.Box => owner.BoxName is { Length: > 0 } box ? box : "Simular Box",
                _ => computers.FirstOrDefault(computer => computer.Id == owner.ComputerId)?.Name ?? "Sai computer",
            };
            var content = new StackPanel { Spacing = 8 };
            content.Children.Add(GroupSidebarTitle(name));
            content.Children.Add(Muted(string.Join(" · ", group.Select(member => member.Session.Name))));
            if (group.Any(member => IsWorking(member.Session))) content.Children.Add(Muted("Working…"));
            if (expandedGroupComputer is null)
            {
                var expand = new Button { Content = "Expand preview" };
                AutomationProperties.SetName(expand, "Expand " + name);
                expand.Click += (_, _) => { expandedGroupComputer = group.Key; RenderGroupSidebar(); };
                content.Children.Add(expand);
            }
            var preview = new Image { Stretch = Stretch.Uniform, MaxHeight = expandedGroupComputer is null ? 230 : 520 };
            preview.Source = groupComputerImages.GetValueOrDefault(group.Key);
            groupScreenPreviews[group.Key] = preview;
            content.Children.Add(preview);
            if (preview.Source is null) content.Children.Add(Muted("Screenshots from this group's turns appear here."));
            GroupSidebarSections.Children.Add(new Border
            {
                Child = content, Padding = new Thickness(12), CornerRadius = new CornerRadius(12),
                Background = Theme("CardBackground"), BorderBrush = Theme("CardBorder"), BorderThickness = new Thickness(1),
            });
        }
    }

    private static TextBlock GroupSidebarTitle(string title) => new()
    {
        Text = title, FontWeight = Microsoft.UI.Text.FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap,
    };

    private void RenderGroupTasks(GroupRoom room)
    {
        GroupSidebarSections.Children.Add(GroupSidebarTitle("Group tasks"));
        if (room.Requests.Count == 0) GroupSidebarSections.Children.Add(Muted("No tasks yet."));
        foreach (var request in room.Requests.AsEnumerable().Reverse())
        {
            int completed = request.Replies.Count(reply => reply.State == GroupReplyState.Completed);
            var label = $"{FirstSentence(request.Text)} ({completed}/{request.Replies.Count})";
            var open = new Button
            {
                Content = new TextBlock { Text = label, TextWrapping = TextWrapping.Wrap },
                HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Left,
            };
            AutomationProperties.SetName(open, label);
            open.Click += (_, _) =>
            {
                if (groupRequestRows.TryGetValue(request, out var row))
                    row.StartBringIntoView(new BringIntoViewOptions { VerticalAlignmentRatio = 0 });
            };
            GroupSidebarSections.Children.Add(open);
            if (GroupAssignmentChoices(room, request) is not { } choices) continue;
            var menu = new MenuFlyout();
            foreach (var choice in choices) menu.Items.Add(choice);
            GroupSidebarSections.Children.Add(new DropDownButton { Content = "Remember assignment", Flyout = menu });
        }
    }

    private GroupMember[] GroupAssignmentCandidates(GroupRoom room, GroupRequest request) => room.Members
        .Where(member => member.Active && conversations.Any(member.MatchesRoute)
            && (request.AttachmentNames.Length == 0 || HarnessRules.AcceptsAttachments(member.Session.Target)))
        .ToArray();

    private MenuFlyoutItem[]? GroupAssignmentChoices(GroupRoom room, GroupRequest request)
    {
        if (!room.CanRememberAssignment(request)) return null;
        var candidates = GroupAssignmentCandidates(room, request);
        if (candidates.Length < 2) return null;
        return candidates.Select(member =>
        {
            var item = new MenuFlyoutItem { Text = $"{member.Session.Name} (@{member.Handle})" };
            AutomationProperties.SetAutomationId(item, "RememberGroupMember-" + member.Handle);
            item.Click += async (_, _) =>
            {
                if (GroupAssignmentCandidates(room, request).Contains(member))
                    await EditGroupAssignments(room, () => room.RememberAssignment(request, member));
            };
            return item;
        }).ToArray();
    }

    private MenuFlyout? GroupAssignmentMenu(GroupRoom room, GroupRequest request)
    {
        if (GroupAssignmentChoices(room, request) is not { } choices) return null;
        var menu = new MenuFlyout();
        var remember = new MenuFlyoutSubItem { Text = "Remember assignment" };
        foreach (var choice in choices) remember.Items.Add(choice);
        menu.Items.Add(remember);
        return menu;
    }

    private bool savingGroupAssignments;

    private async Task EditGroupAssignments(GroupRoom room, Action edit)
    {
        if (savingGroupAssignments) return;
        savingGroupAssignments = true;
        var previous = room.Assignments.ToArray();
        edit();
        bool saved = await SaveGroupRooms();
        if (!saved)
        {
            room.Assignments.Clear();
            room.Assignments.AddRange(previous);
        }
        savingGroupAssignments = false;
        if (shownRoom == room && panelOpen) RenderGroupSidebar();
    }

    private void RenderGroupMemory(GroupRoom room)
    {
        GroupSidebarSections.Children.Add(GroupSidebarTitle("Assignment memory"));
        if (room.Assignments.Count == 0)
            GroupSidebarSections.Children.Add(Muted("Use Remember assignment on a message or task to choose an agent for similar requests."));
        foreach (var rule in room.Assignments.AsEnumerable().Reverse())
        {
            var member = room.Members.FirstOrDefault(candidate => candidate.Active && candidate.Id == rule.MemberId);
            GroupSidebarSections.Children.Add(GroupSidebarTitle($"If the request is similar to “{rule.Request}”"));
            GroupSidebarSections.Children.Add(Muted(member is null ? "Assigned member unavailable" : $"Assign to {member.Session.Name} (@{member.Handle})"));
            var remove = new Button { Content = "Remove rule" };
            remove.Click += async (_, _) => await EditGroupAssignments(room, () => room.Assignments.Remove(rule));
            GroupSidebarSections.Children.Add(remove);
        }
    }

    private void RenderGroupContext()
    {
        GroupSidebarSections.Children.Add(GroupSidebarTitle("Group context"));
        var github = new Button { Content = "GitHub context" };
        github.Click += async (_, _) => await OpenGitHubContext();
        GroupSidebarSections.Children.Add(github);
    }

    private void RenderGroupActions(GroupRoom room)
    {
        var pending = room.Requests.SelectMany(request => request.Replies)
            .SelectMany(reply => reply.Entries)
            .Where(entry => entry.Role == "Needs you" && !entry.Answered
                && (entry.LocalAnswer is not null || entry.ApprovalId is not null)).ToArray();
        GroupSidebarSections.Children.Add(GroupSidebarTitle($"Action items ({pending.Length})"));
        if (pending.Length == 0) GroupSidebarSections.Children.Add(Muted("Nothing needs your attention."));
        foreach (var entry in pending)
        {
            var review = new Button { Content = "Review", HorizontalAlignment = HorizontalAlignment.Left };
            review.Click += (_, _) =>
            {
                var controls = roomReplySurfaces.Values.SelectMany(surface => surface.Approvals)
                    .FirstOrDefault(item => item.Key == entry.Id).Value;
                controls?.StartBringIntoView(new BringIntoViewOptions { VerticalAlignmentRatio = 0.5, AnimationDesired = true });
            };
            GroupSidebarSections.Children.Add(Muted(FirstSentence(entry.Text)));
            GroupSidebarSections.Children.Add(review);
        }
    }

    private void UpdateGroupPreview(Conversation owner, BitmapImage image)
    {
        if (shownRoom is not { } room || !room.Members.Any(member => member.Active && member.Session == owner)) return;
        var key = GroupComputerKey(owner);
        bool first = !groupComputerImages.ContainsKey(key);
        groupComputerImages[key] = image;
        if (!groupScreenPreviews.TryGetValue(key, out var preview)) return;
        if (first) RenderGroupSidebar();
        else preview.Source = image;
    }
}
