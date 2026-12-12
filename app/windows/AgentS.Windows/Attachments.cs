using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using global::Windows.ApplicationModel.DataTransfer;
using global::Windows.Storage;
using global::Windows.Storage.Pickers;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private readonly Dictionary<Conversation, List<string>> attachmentDrafts = [];
    private readonly Dictionary<GroupRoom, List<string>> groupAttachmentDrafts = [];
    private string? attachmentError;

    private List<string> DraftFiles(Conversation owner) =>
        attachmentDrafts.TryGetValue(owner, out var files) ? files : attachmentDrafts[owner] = [];

    private List<string> DraftFiles(GroupRoom room) =>
        groupAttachmentDrafts.TryGetValue(room, out var files) ? files : groupAttachmentDrafts[room] = [];

    private static bool CanAttach(Conversation? owner) => owner is not null && HarnessRules.AcceptsAttachments(owner.Target);

    private (List<string> Files, long Limit, string Folder)? CurrentAttachmentDraft()
    {
        if (shownRoom is { } room)
        {
            var limit = room.Members.Where(member => member.Active)
                .Select(member => HarnessRules.MaxAttachmentBytes(member.Session.Target)).DefaultIfEmpty().Max();
            return (DraftFiles(room), limit, ChatAttachments.FolderFor(GroupFilesRoot, room.Id));
        }
        return selected is { } owner
            ? (DraftFiles(owner), HarnessRules.MaxAttachmentBytes(owner.Target), ChatAttachments.FolderFor(AppIdentity.LocalFolder, owner.Id))
            : null;
    }

    private async void AttachFiles(object sender, RoutedEventArgs e)
    {
        if (CurrentAttachmentDraft() is not { Limit: > 0 } draft) return;
        var picker = new FileOpenPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        var files = await picker.PickMultipleFilesAsync();
        AddAttachments(draft.Files, draft.Limit, files.Select(f => f.Path));
    }

    private static bool CarriesAttachments(DataPackageView data) =>
        data.Contains(StandardDataFormats.StorageItems) || (data.Contains(StandardDataFormats.Bitmap) && !data.Contains(StandardDataFormats.Text));

    private void ChatDragOver(object sender, DragEventArgs e)
    {
        if (CurrentAttachmentDraft() is not { Limit: > 0 } || !CarriesAttachments(e.DataView)) return;
        e.AcceptedOperation = DataPackageOperation.Copy;
        e.DragUIOverride.Caption = "Add to message";
        e.Handled = true;
        ComposerBorder.BorderBrush = (Microsoft.UI.Xaml.Media.Brush)Application.Current.Resources["AccentFillColorDefaultBrush"];
        ComposerBorder.BorderThickness = new Thickness(2);
    }

    private void ChatDragLeave(object sender, DragEventArgs e) => EndDrag();

    private void EndDrag()
    {
        ComposerBorder.BorderBrush = Theme("CardBorder");
        ComposerBorder.BorderThickness = new Thickness(1);
    }

    private async void ChatDrop(object sender, DragEventArgs e)
    {
        EndDrag();
        if (CurrentAttachmentDraft() is not { Limit: > 0 } draft || !CarriesAttachments(e.DataView)) return;
        e.Handled = true;
        var deferral = e.GetDeferral();
        try { await AddFromClipboard(draft, e.DataView, "Dropped image"); }
        finally { deferral.Complete(); }
    }

    private bool PasteFilesFromKeyboard()
    {
        if (CurrentAttachmentDraft() is not { Limit: > 0 } draft) return false;
        var content = Clipboard.GetContent();
        if (!CarriesAttachments(content)) return false;
        _ = AddFromClipboard(draft, content, "Pasted image");
        return true;
    }

    private async void ComposerPaste(object sender, TextControlPasteEventArgs e)
    {
        var room = shownRoom;
        var owner = selected;
        if (room is null && owner is null) return;
        var content = Clipboard.GetContent();
        if (CurrentAttachmentDraft() is { Limit: > 0 } draft && CarriesAttachments(content))
        {
            e.Handled = true;
            await AddFromClipboard(draft, content, "Pasted image");
        }
        else await PasteComposerLinks(Composer, e, content, () => shownRoom == room && selected == owner);
    }

    private async Task AddFromClipboard((List<string> Files, long Limit, string Folder) draft, DataPackageView data, string imageName)
    {
        try
        {
            var paths = data.Contains(StandardDataFormats.StorageItems)
                ? (await data.GetStorageItemsAsync()).OfType<IStorageFile>().Select(file => file.Path).ToArray()
                : [await SaveImage(draft.Folder, await data.GetBitmapAsync(), imageName)];
            AddAttachments(draft.Files, draft.Limit, paths);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Runtime.InteropServices.COMException)
        {
            if (CurrentAttachmentDraft()?.Files != draft.Files) return;
            attachmentError = "Couldn't add the file or image.";
            RenderAttachments();
        }
    }

    private static async Task<string> SaveImage(string folder, global::Windows.Storage.Streams.RandomAccessStreamReference bitmap, string name)
    {
        var directory = Directory.CreateDirectory(Path.Combine(folder, "pasted", Guid.NewGuid().ToString("N")));
        var path = Path.Combine(directory.FullName, $"{name} {DateTime.Now:yyyy-MM-dd HH.mm.ss}.png");
        using (var source = await bitmap.OpenReadAsync())
        using (var target = File.Create(path))
            await source.AsStreamForRead().CopyToAsync(target);
        return path;
    }

    private void AddAttachments(List<string> files, long limit, IEnumerable<string> paths)
    {
        string? error = null;
        foreach (var path in paths)
        {
            var info = new FileInfo(path);
            if (!info.Exists) error = $"{info.Name} isn't a file that can be attached.";
            else if (info.Length == 0) error = $"{info.Name} is empty.";
            else if (info.Length > limit) error = $"{info.Name} is larger than {limit / 1_000_000} MB.";
            else if (!files.Contains(info.FullName, StringComparer.OrdinalIgnoreCase)) files.Add(info.FullName);
        }
        if (CurrentAttachmentDraft()?.Files != files) return;
        attachmentError = error;
        Controls();
    }
    /// <summary>The selected agent's attachments above the composer, and why they can't be sent yet.</summary>
    private void RenderAttachments()
    {
        var draft = CurrentAttachmentDraft();
        AttachButton.Visibility = draft is { Limit: > 0 } ? Visibility.Visible : Visibility.Collapsed;
        AttachButton.IsEnabled = !busy;
        AttachmentStrip.Children.Clear();
        var files = draft?.Files ?? [];
        foreach (var path in files.ToArray())
        {
            var chip = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
            chip.Children.Add(new FontIcon { Glyph = "\uE723", FontSize = 12 });
            chip.Children.Add(new TextBlock { Text = Path.GetFileName(path), MaxWidth = 220, TextTrimming = TextTrimming.CharacterEllipsis, VerticalAlignment = VerticalAlignment.Center });
            var remove = new Button { Content = new FontIcon { Glyph = "\uE711", FontSize = 10 }, Padding = new Thickness(4), Background = null, BorderThickness = new Thickness(0) };
            ToolTipService.SetToolTip(remove, "Remove");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(remove, "Remove " + Path.GetFileName(path));
            remove.Click += (_, _) =>
            {
                files.Remove(path);
                attachmentError = null;
                Controls();
            };
            chip.Children.Add(remove);
            AttachmentStrip.Children.Add(new Border { Child = chip, CornerRadius = new CornerRadius(12), Padding = new Thickness(10, 4, 4, 4), Background = Theme("ChipBackground") });
        }
        AttachmentScroll.Visibility = files.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        var note = attachmentError ?? (files.Count == 0 || selected is null ? null
            : !CanAttach(selected) ? "This agent can't receive file attachments."
            : Blocking(selected) is not null ? "Send attachments when the current task finishes." : null);
        AttachmentNote.Text = note ?? "";
        AttachmentNote.Visibility = note is null ? Visibility.Collapsed : Visibility.Visible;
    }

    /// <summary>A sent message's bubble: its text, then the names of the files that went with it.</summary>
    private static UIElement WithAttachments(TextBlock text, ChatEntry entry)
    {
        if (entry.Attachments is not { Count: > 0 } names) return text;
        var panel = new StackPanel { Spacing = 4 };
        if (!string.IsNullOrEmpty(entry.Text)) panel.Children.Add(text);
        var line = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        line.Children.Add(new FontIcon { Glyph = "\uE723", FontSize = 12, Foreground = text.Foreground });
        line.Children.Add(new TextBlock { Text = string.Join(", ", names), TextWrapping = TextWrapping.Wrap, FontSize = 13, Foreground = text.Foreground, Opacity = 0.85 });
        panel.Children.Add(line);
        return panel;
    }
}
