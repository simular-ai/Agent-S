using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private readonly HistoryStore groupStore = new("groups.json");
    private readonly List<GroupRoom> groupRooms = [];
    private readonly HashSet<GroupRequest> savingGroupRequests = [];
    private static string GroupFilesRoot => Path.Combine(HistoryStore.DataFolder, "group-files");
    private readonly HashSet<GroupRoom> enabledGroupQueues = [];
    private readonly Dictionary<Conversation, ChatSurface> roomReplySurfaces = [];
    private readonly Dictionary<GroupRequest, FrameworkElement> groupRequestRows = [];
    private readonly Dictionary<GroupRoom, GroupChatRow> groupRows = [];
    private readonly Dictionary<GroupRoom, (string Text, (string Member, string Text)? Quote)> roomDrafts = [];
    private readonly Dictionary<GroupRoom, GroupPane> groupPanes = [];

    /// <summary>A rendered group room, kept so switching back to it does not rebuild the whole transcript.</summary>
    private sealed class GroupPane
    {
        public required Grid Content { get; init; }
        public required StackPanel Messages { get; init; }
        public required ScrollViewer Scroll { get; init; }
        public required TextBlock Status { get; init; }
        public required Button ClearQuote { get; init; }
        public required Button Resume { get; init; }
        public long Revision { get; set; }
        public Dictionary<GroupRequest, FrameworkElement> RequestRows { get; set; } = [];
    }
    private bool groupStorageReady, groupPumpScheduled;
    private GroupRoom? shownRoom;
    private StackPanel? groupMessages;
    private ScrollViewer? groupScroll;
    private TextBlock? groupStatus;
    private Button? groupClearQuote;
    private Button? groupResume;
    private (string Member, string Text)? groupQuote;

    private IEnumerable<Conversation> AllAgentSessions => conversations.Concat(groupRooms.SelectMany(room => room.Members.Select(member => member.Session)));
    private bool IsGroupMember(Conversation owner) => groupRooms.Any(room => room.Members.Any(member => member.Session == owner));

    private async Task LoadGroupRooms()
    {
        try
        {
            var saved = await groupStore.Read<GroupRoom>();
            if (saved.Any(room => !Guid.TryParseExact(room.Id, "N", out _))
                || saved.SelectMany(room => room.Members).Any(member => !Guid.TryParse(member.Id, out _)))
                throw new InvalidDataException("Invalid group member.");
            foreach (var room in saved)
            {
                foreach (var member in room.Members) member.Session.Entries = [];
                foreach (var reply in room.Requests.SelectMany(request => request.Replies).Where(reply => reply.State == GroupReplyState.Running))
                    reply.State = GroupReplyState.Interrupted;
                foreach (var request in room.Requests) DiscardFinishedGroupFiles(room, request);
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
        var carries = new Dictionary<string, CheckBox>();
        foreach (var source in candidates.Values)
        {
            var detail = new StackPanel { Spacing = 2 };
            detail.Children.Add(new TextBlock { Text = source.Name });
            detail.Children.Add(new TextBlock { Text = $"{source.Target} · {source.Summary()}", TextWrapping = TextWrapping.Wrap });
            var box = new CheckBox { Content = detail, IsChecked = selectedMembers.Contains(source.Id) };
            AutomationProperties.SetName(box, source.Name);
            boxes[source.Id] = box;
            var row = new StackPanel { Spacing = 2 };
            row.Children.Add(box);
            // A group member runs a conversation of its own, so bringing the notes it saved is a choice, and only
            // an agent that is joining now has something to bring.
            int notes = existing?.Members.Any(member => member.MatchesRoute(source)) == true ? 0 : SavedNoteCount(source);
            if (notes > 0)
            {
                var carry = new CheckBox
                {
                    Content = notes == 1 ? "Bring the note it saved" : $"Bring the {notes} notes it saved",
                    IsChecked = true, Margin = new Thickness(34, 0, 0, 0),
                    Visibility = box.IsChecked == true ? Visibility.Visible : Visibility.Collapsed,
                };
                AutomationProperties.SetName(carry, "Bring " + source.Name + " memory");
                carries[source.Id] = carry;
                row.Children.Add(carry);
            }
            choices.Children.Add(row);
        }
        if (boxes.Count == 0) choices.Children.Add(new TextBlock { Text = "Create an agent first." });
        var form = new StackPanel { Spacing = 10, MinWidth = 320 };
        form.Children.Add(title);
        form.Children.Add(Muted("Group messages are shared with the members assigned to reply and their model providers."));
        form.Children.Add(Muted("Each agent joins as a conversation of its own and brings the notes it saved, unless you turn that off."));
        form.Children.Add(new ScrollViewer { Content = choices, MaxHeight = 360 });
        var dialog = new ContentDialog
        {
            Title = existing is null ? "New group chat" : "Manage group",
            Content = form, PrimaryButtonText = existing is null ? "Create" : "Save", CloseButtonText = "Cancel",
            XamlRoot = Root.XamlRoot,
        };
        void Validate() => dialog.IsPrimaryButtonEnabled = !string.IsNullOrWhiteSpace(title.Text) && boxes.Values.Any(box => box.IsChecked == true);
        title.TextChanged += (_, _) => Validate();
        foreach (var (id, box) in boxes)
        {
            if (carries.TryGetValue(id, out var carry))
            {
                box.Checked += (_, _) => carry.Visibility = Visibility.Visible;
                box.Unchecked += (_, _) => carry.Visibility = Visibility.Collapsed;
            }
            box.Checked += (_, _) => Validate();
            box.Unchecked += (_, _) => Validate();
        }
        Validate();
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        var room = existing ?? new GroupRoom();
        var chosen = boxes.Where(pair => pair.Value.IsChecked == true).Select(pair => pair.Key).ToHashSet();
        room.Name = title.Text.Trim();
        foreach (var member in room.Members) member.Active = false;
        var joining = new List<(Conversation Source, GroupMember Member)>();
        foreach (var source in candidates.Values.Where(source => chosen.Contains(source.Id)))
        {
            var member = room.Members.LastOrDefault(candidate => candidate.MatchesRoute(source));
            if (member is not null) { member.Active = true; continue; }
            member = GroupMember.From(source, room.Members);
            room.Members.Add(member);
            if (carries.GetValueOrDefault(source.Id)?.IsChecked == true) joining.Add((source, member));
        }
        if (existing is null) groupRooms.Add(room);
        if (!await SaveGroupRooms())
        {
            if (existing is null) groupRooms.Remove(room);
            return;
        }
        room.Touch();
        // Memory is copied only once the members are saved, so a cancelled or failed save leaves no files behind.
        var uncarried = joining.Where(pair => !CarryMemory(pair.Source, pair.Member.Session)).Select(pair => pair.Source.Name).ToList();
        if (windowClosed) return;
        if (uncarried.Count > 0) Show("Couldn't carry memory for " + string.Join(", ", uncarried) + ".");
        GroupRow(room).Refresh();
        if (existing is null)
        {
            RebuildAgents();
            Agents.SelectedItem = GroupRow(room);
        }
        else if (shownRoom == room)
        {
            GroupChatTitle.Text = room.Name;
            UpdateGroupApproval();
            RefreshGroupMentions();
            RedrawGroupRoom();
        }
    }

    private void OpenGroupRoom(GroupRoom room)
    {
        // Agent Activity can open a group directly; finish leaving the prior room first.
        if (shownRoom is { } previous && previous != room) CloseGroupRoom();
        shownRoom = room;
        var draft = roomDrafts.GetValueOrDefault(room);
        groupQuote = draft.Quote;
        GroupChatTitle.Text = room.Name;
        GroupChatTitle.Visibility = GroupChatPane.Visibility = GroupHeaderActions.Visibility = Visibility.Visible;
        ModelPill.Visibility = AgentHeaderActions.Visibility = DirectChatPane.Visibility = Visibility.Collapsed;
        UpdateGroupApproval();
        // Switching back to an unchanged room should not rebuild its whole transcript. A running
        // reply is live, so it always takes the fresh path below.
        if (groupPanes.TryGetValue(room, out var cached) && cached.Revision == room.Revision
            && !room.Requests.Any(request => request.Replies.Any(reply => reply.State == GroupReplyState.Running)))
        {
            groupMessages = cached.Messages;
            groupScroll = cached.Scroll;
            groupStatus = cached.Status;
            groupClearQuote = cached.ClearQuote;
            groupResume = cached.Resume;
            roomReplySurfaces.Clear();
            groupRequestRows.Clear();
            foreach (var (request, row) in cached.RequestRows) groupRequestRows[request] = row;
            GroupChatPane.Content = cached.Content;
            Composer.Text = draft.Text ?? "";
            RefreshGroupMentions();
            RefreshGroupStatus();
            if (panelOpen) RenderGroupSidebar();
            return;
        }
        var chrome = new Grid { RowSpacing = 10 };
        chrome.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        chrome.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        chrome.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        var actions = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        var manage = new Button { Content = "Manage members" };
        manage.Click += async (_, _) => await EditGroupRoom(room);
        var tasks = new Button { Content = "Tasks" };
        AutomationProperties.SetAutomationId(tasks, "GroupTasksButton");
        tasks.Click += (_, _) => OpenSidebar(TasksTab);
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
        var statusRow = new Grid { ColumnSpacing = 8 };
        statusRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        statusRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        groupStatus = new TextBlock { TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center };
        groupClearQuote = new Button { Content = "Clear quote" };
        groupClearQuote.Click += (_, _) => { groupQuote = null; RefreshGroupStatus(); };
        Grid.SetColumn(groupClearQuote, 1);
        statusRow.Children.Add(groupStatus);
        statusRow.Children.Add(groupClearQuote);
        Grid.SetRow(statusRow, 2);
        chrome.Children.Add(statusRow);
        GroupChatPane.Content = chrome;
        Composer.Text = draft.Text ?? "";
        groupPanes[room] = new GroupPane
        {
            Content = chrome, Messages = groupMessages!, Scroll = groupScroll!, Status = groupStatus!,
            ClearQuote = groupClearQuote!, Resume = groupResume!, Revision = room.Revision,
        };
        RefreshGroupMentions();
        RedrawGroupRoom();
    }

    private void CloseGroupRoom()
    {
        if (shownRoom is not { } room) return;
        roomDrafts[room] = (Composer.Text, groupQuote);
        roomReplySurfaces.Clear();
        groupRequestRows.Clear();
        groupMessages = null; groupScroll = null; groupStatus = null; groupResume = null; groupClearQuote = null;
        groupQuote = null; shownRoom = null;
        HideGroupMentions();
        GroupChatPane.Content = null;
        GroupChatTitle.Visibility = GroupChatPane.Visibility = GroupHeaderActions.Visibility = Visibility.Collapsed;
        groupComputerImages.Clear();
        groupScreenPreviews.Clear();
        expandedGroupComputer = null;
        GroupSidebarSections.Children.Clear();
        ModelPill.Visibility = AgentHeaderActions.Visibility = DirectChatPane.Visibility = Visibility.Visible;
    }

    private async Task SendGroupMessage(GroupRoom room)
    {
        if (shownRoom != room || !room.Members.Any(member => member.Active)) return;
        string text = Composer.Text.Trim();
        var files = DraftFiles(room);
        if (text.Length == 0 && files.Count == 0) return;
        string requestText = text.Length > 0 ? text : ChatAttachments.Review;
        var quote = groupQuote;
        ChatAttachments? attachments = null;
        var paths = files.ToArray();
        if (paths.Length > 0)
        {
            long limit = room.Recipients(requestText, quote?.Member, hasAttachments: true).Min(member => HarnessRules.MaxAttachmentBytes(member.Session.Target));
            if (limit <= 0)
            {
                Show("One or more recipients can't receive attachments. Choose recipients that support files.");
                return;
            }
            try { attachments = ChatAttachments.Stage(paths, GroupFilesRoot, room.Id, limit); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException)
            {
                Show(error is InvalidDataException ? error.Message : "Couldn't copy the group attachments. Check the files and try again.");
                return;
            }
        }
        var request = room.AddRequest(requestText, quote?.Member, quote?.Text, attachments);
        savingGroupRequests.Add(request);
        files.Clear();
        attachmentError = null;
        groupQuote = null;
        Composer.Text = "";
        Controls();
        RefreshGroupStatus();
        bool saved = await SaveGroupRooms();
        savingGroupRequests.Remove(request);
        if (!saved)
        {
            room.Requests.Remove(request);
            attachments?.Discard();
            files.InsertRange(0, paths.Where(path => !files.Contains(path, StringComparer.OrdinalIgnoreCase)).ToArray());
            if (shownRoom == room) Controls();
            if (shownRoom == room && Composer.Text.Length == 0)
            {
                groupQuote ??= quote;
                Composer.Text = text;
            }
            else if (shownRoom != room && roomDrafts.TryGetValue(room, out var draft) && draft.Text.Length == 0)
                roomDrafts[room] = (text, quote);
            return;
        }
        enabledGroupQueues.Add(room);
        GroupRow(room).Refresh();
        RedrawGroupRoom();
        StartGroupTurns();
    }

    private static string? GroupAttachmentFolder(GroupRoom room, GroupRequest request) =>
        Guid.TryParseExact(request.AttachmentBatch, "N", out _) && Guid.TryParseExact(room.Id, "N", out _)
            ? Path.Combine(ChatAttachments.FolderFor(GroupFilesRoot, room.Id), request.AttachmentBatch!)
            : null;

    private static string[] GroupAttachmentPaths(GroupRoom room, GroupRequest request)
    {
        if (request.AttachmentNames.Length == 0) return [];
        var folder = GroupAttachmentFolder(room, request);
        if (folder is null || request.AttachmentNames.Any(name => string.IsNullOrEmpty(name) || name is "." or ".."
            || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || Path.GetFileName(name) != name))
            throw new InvalidDataException("The group's saved attachments couldn't be read.");
        return request.AttachmentNames.Select((name, index) =>
            Path.Combine(folder, index.ToString(System.Globalization.CultureInfo.InvariantCulture), name)).ToArray();
    }

    private static void DiscardFinishedGroupFiles(GroupRoom room, GroupRequest request)
    {
        if (GroupAttachmentFolder(room, request) is not { } folder ||
            request.Replies.Any(reply => reply.State is GroupReplyState.Queued or GroupReplyState.Running)) return;
        try { Directory.Delete(folder, recursive: true); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
    }

    private void RefreshGroupStatus()
    {
        if (shownRoom is not { } room || groupStatus is not { } status || groupResume is null) return;
        var pending = room.Requests.SelectMany(request => request.Replies).Count(reply => reply.State == GroupReplyState.Queued);
        string members = string.Join(" · ", room.Members.Where(member => member.Active).Select(member => "@" + member.Handle));
        string queued = pending == 0 ? "" : $" · {pending} queued";
        string next = "";
        if (Composer.Text.Trim() is { Length: > 0 } draft && room.Members.Count(member => member.Active) > 1)
        {
            var decision = room.Assign(draft, groupQuote?.Member, DraftFiles(room).Count > 0);
            if (decision.Members.Length > 0)
                next = "\nNext: " + string.Join(" · ", decision.Members.Select(member => "@" + member.Handle)) + " \u2014 " + decision.Reason;
        }
        status.Text = (groupQuote is { } quote ? "Replying to: " + (quote.Text.Length > 100 ? quote.Text[..100] + "…" : quote.Text) + "\n" : "") + members + queued + next;
        groupResume.Visibility = pending != 0 && !enabledGroupQueues.Contains(room) ? Visibility.Visible : Visibility.Collapsed;
        if (groupClearQuote is not null)
            groupClearQuote.Visibility = groupQuote is null ? Visibility.Collapsed : Visibility.Visible;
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
            var text = new TextBlock { Text = request.Text, TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true };
            var requestRow = (FrameworkElement)WithAttachments(text, new ChatEntry
            {
                Text = request.Text, Attachments = request.AttachmentNames.ToList(),
            });
            requestRow.HorizontalAlignment = HorizontalAlignment.Right;
            if (GroupAssignmentMenu(room, request) is { } assignmentMenu) requestRow.ContextFlyout = assignmentMenu;
            groupRequestRows[request] = requestRow;
            messages.Children.Add(requestRow);
            if (request.AssignmentReason is { Length: > 0 } reason)
            {
                string to = string.Join(", ", request.Replies.Select(reply => room.Members.FirstOrDefault(member => member.Id == reply.MemberId)?.Session.Name ?? "Former member"));
                var assigned = Muted($"To {to} \u00b7 {reason}");
                assigned.HorizontalAlignment = HorizontalAlignment.Right;
                AutomationProperties.SetAutomationId(assigned, "GroupAssignmentReason");
                messages.Children.Add(assigned);
            }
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
                            room.Touch();
                            await SaveGroupReply(room, request);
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
                        Composer.Focus(FocusState.Programmatic);
                    };
                    title.Children.Add(replyButton);
                }
                var rows = new StackPanel { Spacing = 6 };
                messages.Children.Add(rows);
                var surface = new ChatSurface(rows, scroll, () => member?.Session, compact: false);
                if (reply.State == GroupReplyState.Running && member is not null) roomReplySurfaces[member.Session] = surface;
                foreach (var entry in reply.Entries.Where(GroupRoom.ShowsInReply)) Draw(entry, surface);
                surface.OpenGroup?.Refresh();
            }
        }
        if (groupPanes.TryGetValue(room, out var pane))
        {
            pane.Revision = room.Revision;
            pane.RequestRows = new(groupRequestRows);
        }
        RefreshGroupStatus();
        if (panelOpen) RenderGroupSidebar();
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
            foreach (var request in room.Requests.Where(request => !savingGroupRequests.Contains(request)).ToArray())
            foreach (var reply in request.Replies.Where(reply => reply.State == GroupReplyState.Queued))
            {
                if (replies.Any(active => active.MemberId == reply.MemberId && active.State == GroupReplyState.Running)) continue;
                var member = room.Members.FirstOrDefault(candidate => candidate.Id == reply.MemberId && candidate.Active);
                var source = member is null ? null : conversations.FirstOrDefault(agent => agent.Id == member.SourceId);
                bool canUseRoute = member is not null && source is not null && member.MatchesRoute(source);
                if (canUseRoute && (Blocking(member!.Session) is not null || GetChatAccountState(member.Session) is { Pending: true })) continue;
                if (!canUseRoute || !CanRun(member!.Session) ||
                    (request.AttachmentNames.Length > 0 && !CanAttach(member.Session)))
                {
                    reply.State = GroupReplyState.Interrupted;
                    room.Touch();
                    reply.Entries.Add(new ChatEntry { Role = "Error", Text = !canUseRoute ? "This member was removed or its settings changed. Open Manage members to review." : "This member's computer or account needs attention. Open its individual chat to check setup." });
                    _ = SaveGroupReply(room, request);
                    if (shownRoom == room) RedrawGroupRoom();
                    continue;
                }
                _ = RunGroupReply(room, request, reply, member!.Session);
            }
            if (replies.All(reply => reply.State is not (GroupReplyState.Queued or GroupReplyState.Running))) enabledGroupQueues.Remove(room);
        }
    }

    private async Task SaveGroupReply(GroupRoom room, GroupRequest request)
    {
        if (await SaveGroupRooms()) DiscardFinishedGroupFiles(room, request);
    }

    private async Task RunGroupReply(GroupRoom room, GroupRequest request, GroupReply reply, Conversation session)
    {
        reply.State = GroupReplyState.Running;
        room.Touch();
        GroupRow(room).Refresh();
        session.Entries = reply.Entries;
        if (shownRoom == room) RedrawGroupRoom();
        try
        {
            var succeeded = await RunTurn(session, request.Text, GroupAttachmentPaths(room, request), room.Prompt(request));
            reply.State = succeeded && reply.Entries.Any(entry => entry.Role is "Agent" or "Sai")
                && !reply.Entries.Any(entry => entry.Role == "Error")
                ? GroupReplyState.Completed : GroupReplyState.Interrupted;
        }
        catch (InvalidDataException error)
        {
            reply.Entries.Add(new ChatEntry { Role = "Error", Text = error.Message });
        }
        finally
        {
            if (reply.State == GroupReplyState.Running) reply.State = GroupReplyState.Interrupted;
            room.Touch();
            session.Entries = [];
            await SaveGroupReply(room, request);
            if (!windowClosed)
            {
                GroupRow(room).Refresh();
                if (shownRoom == room) RedrawGroupRoom();
            }
            StartGroupTurns();
        }
    }
}
