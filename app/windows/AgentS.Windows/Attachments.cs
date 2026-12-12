using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using global::Windows.ApplicationModel.DataTransfer;
using global::Windows.Storage;
using global::Windows.Storage.Pickers;

namespace AgentS.Windows;

/// <summary>
/// Files and images attached in the chat, as on macOS: the "+" button, drag and drop, and paste add them to the
/// selected agent's next message. The Private computer, This PC and Sai take them; Box doesn't.
/// </summary>
public sealed partial class MainWindow
{
    private readonly Dictionary<Conversation, List<string>> attachmentDrafts = [];
    private string? attachmentError;

    private List<string> DraftFiles(Conversation owner) =>
        attachmentDrafts.TryGetValue(owner, out var files) ? files : attachmentDrafts[owner] = [];

    private static bool CanAttach(Conversation? owner) => owner is not null && HarnessRules.AcceptsAttachments(owner.Target);

    private async void AttachFiles(object sender, RoutedEventArgs e)
    {
        if (selected is not { } owner || !CanAttach(owner)) return;
        var picker = new FileOpenPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        var files = await picker.PickMultipleFilesAsync();
        AddAttachments(owner, files.Select(f => f.Path));
    }

    /// <summary>Files, or an image dragged from a browser or another app; dragged text still goes into the message box.</summary>
    private static bool CarriesAttachments(DataPackageView data) =>
        data.Contains(StandardDataFormats.StorageItems) || (data.Contains(StandardDataFormats.Bitmap) && !data.Contains(StandardDataFormats.Text));

    private void ChatDragOver(object sender, DragEventArgs e)
    {
        if (!CanAttach(selected) || !CarriesAttachments(e.DataView)) return;
        e.AcceptedOperation = global::Windows.ApplicationModel.DataTransfer.DataPackageOperation.Copy;
        e.DragUIOverride.Caption = "Add to message";
        e.Handled = true;
        // The composer's outline shows where the files go.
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
        if (selected is not { } owner || !CanAttach(owner) || !CarriesAttachments(e.DataView)) return;
        e.Handled = true;
        var deferral = e.GetDeferral();
        try
        {
            if (e.DataView.Contains(StandardDataFormats.StorageItems))
                AddAttachments(owner, (await e.DataView.GetStorageItemsAsync()).OfType<IStorageFile>().Select(f => f.Path));
            else AddAttachments(owner, [await SaveImage(owner, await e.DataView.GetBitmapAsync(), "Dropped image")]);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Runtime.InteropServices.COMException)
        {
            attachmentError = "Couldn't add the dropped item."; RenderAttachments();
        }
        finally { deferral.Complete(); }
    }

    /// <summary>Saves a dropped or pasted image as a PNG under the agent's folder, so it attaches like a file.</summary>
    private static async Task<string> SaveImage(Conversation owner, global::Windows.Storage.Streams.RandomAccessStreamReference bitmap, string name)
    {
        var folder = Directory.CreateDirectory(Path.Combine(ChatAttachments.FolderFor(AppIdentity.LocalFolder, owner.Id), "pasted", Guid.NewGuid().ToString("N")));
        var path = Path.Combine(folder.FullName, $"{name} {DateTime.Now:yyyy-MM-dd HH.mm.ss}.png");
        using (var source = await bitmap.OpenReadAsync())
        using (var target = File.Create(path))
            await source.AsStreamForRead().CopyToAsync(target);
        return path;
    }

    /// <summary>Pasting copied files, or an image, attaches it; text pastes as usual.</summary>
    private async void ComposerPaste(object sender, TextControlPasteEventArgs e)
    {
        if (shownRoom is { } room)
        {
            await PasteComposerLinks(Composer, e, Clipboard.GetContent(), () => shownRoom == room);
            return;
        }
        if (selected is not { } owner) return;
        var content = Clipboard.GetContent();
        if (CanAttach(owner) && content.Contains(StandardDataFormats.StorageItems))
        {
            e.Handled = true;
            AddAttachments(owner, (await content.GetStorageItemsAsync()).OfType<IStorageFile>().Select(f => f.Path));
        }
        else if (CanAttach(owner) && content.Contains(StandardDataFormats.Bitmap) && !content.Contains(StandardDataFormats.Text))
        {
            e.Handled = true;
            AddAttachments(owner, [await SaveImage(owner, await content.GetBitmapAsync(), "Pasted image")]);
        }
        else await PasteComposerLinks(Composer, e, content, () => selected == owner);
    }

    private void AddAttachments(Conversation owner, IEnumerable<string> paths)
    {
        var files = DraftFiles(owner);
        var limit = HarnessRules.MaxAttachmentBytes(owner.Target);
        attachmentError = null;
        foreach (var path in paths)
        {
            var info = new FileInfo(path);
            if (!info.Exists) attachmentError = $"{info.Name} isn't a file that can be attached.";
            else if (info.Length == 0) attachmentError = $"{info.Name} is empty.";
            else if (info.Length > limit) attachmentError = $"{info.Name} is larger than {limit / 1_000_000} MB.";
            else if (!files.Contains(info.FullName, StringComparer.OrdinalIgnoreCase)) files.Add(info.FullName);
        }
        RenderAttachments();
        Controls();
    }

    private void RemoveAttachment(Conversation owner, string path)
    {
        DraftFiles(owner).Remove(path);
        attachmentError = null;
        RenderAttachments();
        Controls();
    }

    /// <summary>The selected agent's attachments above the composer, and why they can't be sent yet.</summary>
    private void RenderAttachments()
    {
        AttachButton.Visibility = CanAttach(selected) ? Visibility.Visible : Visibility.Collapsed;
        AttachmentStrip.Children.Clear();
        var files = selected is { } owner ? DraftFiles(owner) : [];
        foreach (var path in files.ToArray())
        {
            var chip = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
            chip.Children.Add(new FontIcon { Glyph = "\uE723", FontSize = 12 });
            chip.Children.Add(new TextBlock { Text = Path.GetFileName(path), MaxWidth = 220, TextTrimming = TextTrimming.CharacterEllipsis, VerticalAlignment = VerticalAlignment.Center });
            var remove = new Button { Content = new FontIcon { Glyph = "\uE711", FontSize = 10 }, Padding = new Thickness(4), Background = null, BorderThickness = new Thickness(0) };
            ToolTipService.SetToolTip(remove, "Remove");
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(remove, "Remove " + Path.GetFileName(path));
            var owner2 = selected!;
            remove.Click += (_, _) => RemoveAttachment(owner2, path);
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
