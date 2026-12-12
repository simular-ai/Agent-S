using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private readonly HistoryStore groupStore = new("groups.json");
    private readonly List<GroupRoom> groupRooms = [];
    private readonly HashSet<GroupRoom> enabledGroupQueues = [];
    private readonly Dictionary<Conversation, ChatSurface> roomReplySurfaces = [];
    private readonly Dictionary<GroupRequest, FrameworkElement> groupRequestRows = [];
    private readonly Dictionary<GroupRoom, GroupChatRow> groupRows = [];
    private readonly Dictionary<GroupRoom, (string Text, (string Member, string Text)? Quote)> roomDrafts = [];
    private bool groupStorageReady, groupPumpScheduled;
    private GroupRoom? shownRoom;
    private StackPanel? groupMessages;
    private ScrollViewer? groupScroll;
    private TextBox? groupComposer;
    private TextBlock? groupStatus;
    private Button? groupResume;
    private (string Member, string Text)? groupQuote;

    private IEnumerable<Conversation> AllAgentSessions => conversations.Concat(groupRooms.SelectMany(room => room.Members.Select(member => member.Session)));
    private bool IsGroupMember(Conversation owner) => groupRooms.Any(room => room.Members.Any(member => member.Session == owner));

    private async Task LoadGroupRooms()
    {
        try
        {
            var saved = await groupStore.Read<GroupRoom>();
            if (saved.SelectMany(room => room.Members).Any(member => !Guid.TryParse(member.Id, out _)))
                throw new InvalidDataException("Invalid group member.");
            foreach (var room in saved)
            {
                foreach (var member in room.Members) member.Session.Entries = [];
                foreach (var reply in room.Requests.SelectMany(request => request.Replies).Where(reply => reply.State == GroupReplyState.Running))
                    reply.State = GroupReplyState.Interrupted;
            }
            groupRooms.AddRange(saved);
            groupStorageReady = true;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException)
        { Show("Couldn't load group chats. Their saved history is still on disk."); }
        if (!windowClosed)
        {
            GroupChatsButton.IsEnabled = groupStorageReady;
            if (groupRooms.Count > 0) RebuildAgents();
        }
    }

    private async Task<bool> SaveGroupRooms()
    {
        if (!groupStorageReady) return false;
        try { await groupStore.Save(groupRooms); return true; }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            if (groupStatus is not null) groupStatus.Text = "Couldn't save group history. Check Windows storage.";
            else if (!windowClosed) Show("Couldn't save group history. Check Windows storage.");
            return false;
        }
    }

    private GroupChatRow GroupRow(GroupRoom room)
    {
        if (!groupRows.TryGetValue(room, out var row)) groupRows[room] = row = new GroupChatRow(room);
        return row;
    }

    private async void GroupChatsClick(object sender, RoutedEventArgs e) => await EditGroupRoom(null);

    private async Task EditGroupRoom(GroupRoom? existing)
    {
        var title = new TextBox { Header = "Group name", MaxLength = 100, Text = existing?.Name ?? "" };
        AutomationProperties.SetAutomationId(title, "GroupName");
        var choices = new StackPanel { Spacing = 8 };
        var candidates = conversations.ToDictionary(agent => agent.Id);
        var selectedMembers = existing?.Members.Where(member => member.Active).Select(member => member.SourceId).ToHashSet() ?? [];
        var boxes = new Dictionary<string, CheckBox>();
        foreach (var source in candidates.Values)
        {
            var detail = new StackPanel { Spacing = 2 };
            detail.Children.Add(new TextBlock { Text = source.Name });
            detail.Children.Add(new TextBlock { Text = $"{source.Target} · {source.Summary()}", TextWrapping = TextWrapping.Wrap });
            var box = new CheckBox { Content = detail, IsChecked = selectedMembers.Contains(source.Id) };
            AutomationProperties.SetName(box, source.Name);
            boxes[source.Id] = box;
            choices.Children.Add(box);
        }
        if (boxes.Count == 0) choices.Children.Add(new TextBlock { Text = "Create an agent first." });
        var form = new StackPanel { Spacing = 10, MinWidth = 320 };
        form.Children.Add(title);
        form.Children.Add(Muted("Group messages are shared with the members assigned to reply and their model providers."));
        form.Children.Add(new ScrollViewer { Content = choices, MaxHeight = 360 });
        var dialog = new ContentDialog
        {
            Title = existing is null ? "New group chat" : "Manage group",
            Content = form, PrimaryButtonText = existing is null ? "Create" : "Save", CloseButtonText = "Cancel",
            XamlRoot = Root.XamlRoot,
        };
        void Validate() => dialog.IsPrimaryButtonEnabled = !string.IsNullOrWhiteSpace(title.Text) && boxes.Values.Any(box => box.IsChecked == true);
        title.TextChanged += (_, _) => Validate();
        foreach (var box in boxes.Values)
        {
            box.Checked += (_, _) => Validate();
            box.Unchecked += (_, _) => Validate();
        }
        Validate();
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        var room = existing ?? new GroupRoom();
        var chosen = boxes.Where(pair => pair.Value.IsChecked == true).Select(pair => pair.Key).ToHashSet();
        room.Name = title.Text.Trim();
        foreach (var member in room.Members) member.Active = false;
        foreach (var source in candidates.Values.Where(source => chosen.Contains(source.Id)))
        {
            var member = room.Members.LastOrDefault(candidate => candidate.MatchesRoute(source));
            if (member is null) room.Members.Add(GroupMember.From(source, room.Members));
            else member.Active = true;
        }
        if (existing is null) groupRooms.Add(room);
        if (!await SaveGroupRooms())
        {
            if (existing is null) groupRooms.Remove(room);
            return;
        }
        if (windowClosed) return;
        GroupRow(room).Refresh();
        if (existing is null)
        {
            RebuildAgents();
            Agents.SelectedItem = GroupRow(room);
        }
        else if (shownRoom == room)
        {
            GroupChatTitle.Text = room.Name;
            RedrawGroupRoom();
        }
    }

    private void OpenGroupRoom(GroupRoom room)
    {
        shownRoom = room;
        var draft = roomDrafts.GetValueOrDefault(room);
        groupQuote = draft.Quote;
        GroupChatTitle.Text = room.Name;
        GroupChatTitle.Visibility = GroupChatPane.Visibility = Visibility.Visible;
        ModelPill.Visibility = AgentHeaderActions.Visibility = DirectChatPane.Visibility = Visibility.Collapsed;
        var chrome = new Grid { RowSpacing = 10 };
        chrome.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        chrome.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        chrome.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        chrome.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        var actions = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        var manage = new Button { Content = "Manage members" };
        manage.Click += async (_, _) => await EditGroupRoom(room);
        var tasks = new Button { Content = "Tasks" };
        AutomationProperties.SetAutomationId(tasks, "GroupTasksButton");
        tasks.Click += (_, _) => OpenGroupTasks(tasks, room);
        actions.Children.Add(tasks);
        actions.Children.Add(manage);
        groupResume = new Button { Content = "Resume queued replies" };
        groupResume.Click += (_, _) => { enabledGroupQueues.Add(room); StartGroupTurns(); RedrawGroupRoom(); };
        actions.Children.Add(groupResume);
        chrome.Children.Add(actions);
        groupMessages = new StackPanel { Spacing = 12 };
        groupScroll = new ScrollViewer { Content = groupMessages, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        Grid.SetRow(groupScroll, 1);
        chrome.Children.Add(groupScroll);
        groupStatus = new TextBlock { TextWrapping = TextWrapping.Wrap };
        Grid.SetRow(groupStatus, 2);
        chrome.Children.Add(groupStatus);
        var compose = new StackPanel { Spacing = 8 };
        groupComposer = new TextBox
        {
            AcceptsReturn = true, MaxHeight = 130, TextWrapping = TextWrapping.Wrap,
            Text = draft.Text ?? "",
            PlaceholderText = "Message the group or @mention a member",
        };
        AutomationProperties.SetAutomationId(groupComposer, "GroupComposer");
        var composer = groupComposer;
        composer.Paste += async (_, args) => await PasteComposerLinks(composer, args,
            global::Windows.ApplicationModel.DataTransfer.Clipboard.GetContent(), () => shownRoom == room);
        compose.Children.Add(composer);
        var commands = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        var send = new Button { Content = "Send" };
        AutomationProperties.SetAutomationId(send, "SendGroupMessage");
        send.Click += async (_, _) => await SendGroupMessage(room);
        var clearQuote = new Button { Content = "Clear quote" };
        clearQuote.Click += (_, _) => { groupQuote = null; RefreshGroupStatus(); };
        commands.Children.Add(send);
        commands.Children.Add(clearQuote);
        compose.Children.Add(commands);
        Grid.SetRow(compose, 3);
        chrome.Children.Add(compose);
        GroupChatPane.Content = chrome;
        RedrawGroupRoom();
    }

    private void CloseGroupRoom()
    {
        if (shownRoom is not { } room) return;
        roomDrafts[room] = (groupComposer?.Text ?? "", groupQuote);
        roomReplySurfaces.Clear();
        groupRequestRows.Clear();
        groupComposer = null; groupMessages = null; groupScroll = null; groupStatus = null; groupResume = null;
        groupQuote = null; shownRoom = null;
        GroupChatPane.Content = null;
        GroupChatTitle.Visibility = GroupChatPane.Visibility = Visibility.Collapsed;
        ModelPill.Visibility = AgentHeaderActions.Visibility = DirectChatPane.Visibility = Visibility.Visible;
    }

    private async Task SendGroupMessage(GroupRoom room)
    {
        if (shownRoom != room || groupComposer is not { } editor || editor.Text.Trim() is not { Length: > 0 } text) return;
        if (!room.Members.Any(member => member.Active)) return;
        var quote = groupQuote;
        editor.Text = "";
        groupQuote = null;
        var request = room.AddRequest(text, quote?.Member, quote?.Text);
        if (!await SaveGroupRooms())
        {
            room.Requests.Remove(request);
            if (shownRoom == room && editor.Text.Length == 0) editor.Text = text;
            return;
        }
        enabledGroupQueues.Add(room);
        GroupRow(room).Refresh();
        RedrawGroupRoom();
        StartGroupTurns();
    }

    private void RefreshGroupStatus()
    {
        if (shownRoom is not { } room || groupStatus is not { } status || groupResume is null) return;
        var pending = room.Requests.SelectMany(request => request.Replies).Count(reply => reply.State == GroupReplyState.Queued);
        string members = string.Join(" · ", room.Members.Where(member => member.Active).Select(member => "@" + member.Handle));
        string queued = pending == 0 ? "" : $" · {pending} queued";
        status.Text = (groupQuote is { } quote ? "Replying to: " + (quote.Text.Length > 100 ? quote.Text[..100] + "…" : quote.Text) + "\n" : "") + members + queued;
        groupResume.Visibility = pending != 0 && !enabledGroupQueues.Contains(room) ? Visibility.Visible : Visibility.Collapsed;
    }

    private void OpenGroupTasks(Button button, GroupRoom room)
    {
        var menu = new MenuFlyout();
        if (room.Requests.Count == 0) menu.Items.Add(new MenuFlyoutItem { Text = "No tasks yet", IsEnabled = false });
        foreach (var request in room.Requests.Reverse<GroupRequest>())
        {
            var complete = request.Replies.Count(reply => reply.State == GroupReplyState.Completed);
            var item = new MenuFlyoutItem { Text = $"{FirstSentence(request.Text)} ({complete}/{request.Replies.Count})" };
            item.Click += (_, _) =>
            {
                if (groupRequestRows.TryGetValue(request, out var row))
                    row.StartBringIntoView(new BringIntoViewOptions { VerticalAlignmentRatio = 0 });
            };
            menu.Items.Add(item);
        }
        menu.ShowAt(button);
    }

    private void RedrawGroupRoom()
    {
        if (shownRoom is not { } room || groupMessages is not { } messages || groupScroll is not { } scroll) return;
        bool following = scroll.ScrollableHeight - scroll.VerticalOffset < 64;
        roomReplySurfaces.Clear();
        groupRequestRows.Clear();
        messages.Children.Clear();
        if (room.Requests.Count == 0) messages.Children.Add(Muted("Send a message or @mention a member."));
        foreach (var request in room.Requests)
        {
            if (request.Quote is { } quote) messages.Children.Add(Muted(quote.Length > 160 ? quote[..160] + "…" : quote));
            var requestRow = new TextBlock { Text = request.Text, TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true, HorizontalAlignment = HorizontalAlignment.Right };
            groupRequestRows[request] = requestRow;
            messages.Children.Add(requestRow);
            foreach (var reply in request.Replies)
            {
                var member = room.Members.FirstOrDefault(candidate => candidate.Id == reply.MemberId);
                var title = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
                title.Children.Add(new TextBlock { Text = $"{member?.Session.Name ?? "Former member"} · {reply.State}", VerticalAlignment = VerticalAlignment.Center });
                messages.Children.Add(title);
                if (reply.State is GroupReplyState.Queued or GroupReplyState.Running)
                {
                    var stop = new Button { Content = reply.State == GroupReplyState.Queued ? "Cancel" : "Stop" };
                    stop.Click += async (_, _) =>
                    {
                        if (reply.State == GroupReplyState.Running && member is not null) RequestStop(member.Session);
                        else if (reply.State == GroupReplyState.Queued)
                        {
                            reply.State = GroupReplyState.Interrupted;
                            await SaveGroupRooms();
                            RedrawGroupRoom();
                        }
                    };
                    title.Children.Add(stop);
                }
                var answer = reply.Entries.LastOrDefault(entry => (entry.Role is "Agent" or "Sai") && entry.Text.Length > 0)?.Text;
                if (answer is not null && reply.State == GroupReplyState.Completed)
                {
                    var replyButton = new Button { Content = "Reply" };
                    replyButton.Click += (_, _) =>
                    {
                        groupQuote = (reply.MemberId, answer);
                        RefreshGroupStatus();
                        groupComposer?.Focus(FocusState.Programmatic);
                    };
                    title.Children.Add(replyButton);
                }
                var rows = new StackPanel { Spacing = 6 };
                messages.Children.Add(rows);
                var surface = new ChatSurface(rows, scroll, () => member?.Session, compact: false);
                if (reply.State == GroupReplyState.Running && member is not null) roomReplySurfaces[member.Session] = surface;
                foreach (var entry in reply.Entries.Where(entry => entry.Role != "You")) Draw(entry, surface);
                surface.OpenGroup?.Refresh();
            }
        }
        RefreshGroupStatus();
        if (following) DispatcherQueue.TryEnqueue(() =>
        {
            if (groupScroll == scroll) scroll.ChangeView(null, scroll.ScrollableHeight, null, true);
        });
    }

    private void ScheduleGroupTurns()
    {
        if (windowClosed || closing || busy || groupPumpScheduled || enabledGroupQueues.Count == 0) return;
        groupPumpScheduled = DispatcherQueue.TryEnqueue(() =>
        {
            groupPumpScheduled = false;
            StartGroupTurns();
        });
    }

    private void StartGroupTurns()
    {
        if (windowClosed || closing || busy) return;
        foreach (var room in enabledGroupQueues.ToArray())
        {
            var replies = room.Requests.SelectMany(request => request.Replies).ToArray();
            foreach (var request in room.Requests.ToArray())
            foreach (var reply in request.Replies.Where(reply => reply.State == GroupReplyState.Queued))
            {
                if (replies.Any(active => active.MemberId == reply.MemberId && active.State == GroupReplyState.Running)) continue;
                var member = room.Members.FirstOrDefault(candidate => candidate.Id == reply.MemberId && candidate.Active);
                var source = member is null ? null : conversations.FirstOrDefault(agent => agent.Id == member.SourceId);
                bool canUseRoute = member is not null && source is not null && member.MatchesRoute(source);
                if (canUseRoute && (Blocking(member!.Session) is not null || GetChatAccountState(member.Session) is { Pending: true })) continue;
                if (!canUseRoute || !CanRun(member!.Session))
                {
                    reply.State = GroupReplyState.Interrupted;
                    reply.Entries.Add(new ChatEntry { Role = "Error", Text = !canUseRoute ? "This member was removed or its settings changed. Open Manage members to review." : "This member's computer or account needs attention. Open its individual chat to check setup." });
                    _ = SaveGroupRooms();
                    if (shownRoom == room) RedrawGroupRoom();
                    continue;
                }
                _ = RunGroupReply(room, request, reply, member!.Session);
            }
            if (replies.All(reply => reply.State is not (GroupReplyState.Queued or GroupReplyState.Running))) enabledGroupQueues.Remove(room);
        }
    }

    private async Task RunGroupReply(GroupRoom room, GroupRequest request, GroupReply reply, Conversation session)
    {
        reply.State = GroupReplyState.Running;
        GroupRow(room).Refresh();
        session.Entries = reply.Entries;
        if (shownRoom == room) RedrawGroupRoom();
        try
        {
            var succeeded = await RunTurn(session, request.Text, routedPrompt: room.Prompt(request));
            reply.State = succeeded && reply.Entries.Any(entry => entry.Role is "Agent" or "Sai")
                && !reply.Entries.Any(entry => entry.Role == "Error")
                ? GroupReplyState.Completed : GroupReplyState.Interrupted;
        }
        finally
        {
            if (reply.State == GroupReplyState.Running) reply.State = GroupReplyState.Interrupted;
            session.Entries = [];
            await SaveGroupRooms();
            if (!windowClosed)
            {
                GroupRow(room).Refresh();
                if (shownRoom == room) RedrawGroupRoom();
            }
            StartGroupTurns();
        }
    }
}
