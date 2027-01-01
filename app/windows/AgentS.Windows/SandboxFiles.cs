using System.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media.Imaging;
using global::Windows.ApplicationModel.DataTransfer;
using global::Windows.Storage;
using global::Windows.Storage.Pickers;
using global::Windows.Storage.Streams;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private string sandboxFilePath = "";
    private bool sandboxFileBusy, sandboxFileReady;

    private string SandboxChild(string name) => sandboxFilePath.Length == 0 ? name : sandboxFilePath + "/" + name;

    private Task ReloadSandboxFiles() => UseSandboxFiles(LoadSandboxFiles);

    private async Task UseSandboxFiles(Func<Task> operation)
    {
        if (sandboxFileBusy || windowClosed) return;
        sandboxFileBusy = true;
        SandboxFilesControls();
        try { await operation(); }
        catch (Exception error) when (error is PrivateComputerException or IOException or UnauthorizedAccessException or FormatException
            or System.Text.Json.JsonException or System.Runtime.InteropServices.COMException)
        {
            if (!windowClosed) SandboxFileStatus.Text = error is PrivateComputerException ? error.Message : "Couldn't complete the file operation.";
        }
        finally
        {
            sandboxFileBusy = false;
            if (!windowClosed) SandboxFilesControls();
        }
    }

    private void SandboxFilesControls()
    {
        SandboxFilesUp.IsEnabled = !sandboxFileBusy && sandboxFilePath.Length > 0;
        SandboxFilesRefresh.IsEnabled = !sandboxFileBusy;
        SandboxFilesUpload.IsEnabled = !sandboxFileBusy && sandboxFileReady;
        SandboxFileRows.IsHitTestVisible = !sandboxFileBusy;
        SandboxFilesProgress.IsActive = sandboxFileBusy;
    }

    private async Task LoadSandboxFiles()
    {
        sandboxFileReady = false;
        SandboxFileRows.Children.Clear();
        SandboxFileLocation.Text = sandboxFilePath.Length == 0 ? "~/work" : "~/work/" + sandboxFilePath;
        if (!await WslComputer.SandboxFilesAvailable(CancellationToken.None))
        {
            if (!windowClosed) SandboxFileStatus.Text = "Turn on the Private computer, then refresh to see its files.";
            return;
        }

        var folder = await WslComputer.ListSandboxFiles(sandboxFilePath, CancellationToken.None);
        if (windowClosed) return;
        sandboxFileReady = true;
        SandboxFileStatus.Text = folder.Truncated ? "Showing the first 500 items." : folder.Entries.Length == 0 ? "This folder is empty." : "";
        foreach (var file in folder.Entries.OrderByDescending(file => file.IsDirectory).ThenBy(file => file.Name, StringComparer.OrdinalIgnoreCase))
        {
            var row = new Grid { ColumnSpacing = 6 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var label = new TextBlock { Text = file.Name, TextTrimming = TextTrimming.CharacterEllipsis };
            var open = new Button { Content = label, HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Left };
            ToolTipService.SetToolTip(open, file.Name);
            AutomationProperties.SetName(open, file.IsDirectory ? "Open " + file.Name : "Preview " + file.Name);
            open.Click += async (_, _) => await UseSandboxFiles(async () =>
            {
                if (file.IsDirectory)
                {
                    sandboxFilePath = SandboxChild(file.Name);
                    await LoadSandboxFiles();
                }
                else await PreviewSandboxFile(file);
            });
            row.Children.Add(open);
            if (!file.IsDirectory)
            {
                var download = new Button { Content = new FontIcon { Glyph = "\uE896", FontSize = 14 }, IsEnabled = file.Size <= WslComputer.SandboxFileLimit };
                AutomationProperties.SetName(download, "Save " + file.Name);
                ToolTipService.SetToolTip(download, "Save a copy");
                download.Click += async (_, _) => await UseSandboxFiles(() => SaveSandboxFile(file));
                Grid.SetColumn(download, 1);
                row.Children.Add(download);
            }
            SandboxFileRows.Children.Add(row);
        }
    }

    private async void SandboxFilesUpClick(object sender, RoutedEventArgs args)
    {
        if (sandboxFileBusy) return;
        int slash = sandboxFilePath.LastIndexOf('/');
        sandboxFilePath = slash < 0 ? "" : sandboxFilePath[..slash];
        await ReloadSandboxFiles();
    }

    private async void SandboxFilesRefreshClick(object sender, RoutedEventArgs args) => await ReloadSandboxFiles();

    private async void SandboxFilesUploadClick(object sender, RoutedEventArgs args) => await UseSandboxFiles(async () =>
    {
        var picker = new FileOpenPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        await UploadSandboxFiles(await picker.PickMultipleFilesAsync());
    });

    private void SandboxFilesDragOver(object sender, DragEventArgs args)
    {
        if (sandboxFileReady && !sandboxFileBusy && args.DataView.Contains(StandardDataFormats.StorageItems))
        {
            args.AcceptedOperation = DataPackageOperation.Copy;
            args.Handled = true;
        }
    }

    private async void SandboxFilesDrop(object sender, DragEventArgs args)
    {
        if (!sandboxFileReady || sandboxFileBusy || !args.DataView.Contains(StandardDataFormats.StorageItems)) return;
        args.Handled = true;
        var deferral = args.GetDeferral();
        try
        {
            await UseSandboxFiles(async () => await UploadSandboxFiles((await args.DataView.GetStorageItemsAsync()).OfType<StorageFile>()));
        }
        finally { deferral.Complete(); }
    }

    private async Task UploadSandboxFiles(IEnumerable<StorageFile> files)
    {
        int uploaded = 0;
        string? failure = null;
        foreach (var file in files)
        {
            try
            {
                using var input = await file.OpenStreamForReadAsync();
                await WslComputer.UploadSandboxFile(SandboxChild(file.Name), input, CancellationToken.None);
                uploaded++;
            }
            catch (PrivateComputerException error) { failure = error.Message; break; }
        }
        if (uploaded != 0) await LoadSandboxFiles();
        if (!windowClosed && failure is not null) SandboxFileStatus.Text = failure;
    }

    private async Task SaveSandboxFile(SandboxFile file)
    {
        var bytes = await WslComputer.ReadSandboxFile(SandboxChild(file.Name), preview: false, CancellationToken.None);
        if (windowClosed) return;
        var safeName = string.Concat(file.Name.Select(character => Path.GetInvalidFileNameChars().Contains(character) ? '_' : character)).TrimEnd('.', ' ');
        var picker = new FileSavePicker();
        var extension = Path.GetExtension(safeName);
        picker.SuggestedFileName = safeName.Length > 0 ? Path.GetFileNameWithoutExtension(safeName) : "Sandbox file";
        picker.FileTypeChoices.Add("File", [extension.Length > 1 ? extension : ".bin"]);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(this));
        if (await picker.PickSaveFileAsync() is not { } target) return;
        using var output = await target.OpenStreamForWriteAsync();
        output.SetLength(0);
        await output.WriteAsync(bytes);
    }

    private async Task PreviewSandboxFile(SandboxFile file)
    {
        UIElement preview = Muted("Save a copy to open this file on Windows.");
        if (file.Size <= 2_000_000)
        {
            byte[] bytes = await WslComputer.ReadSandboxFile(SandboxChild(file.Name), preview: true, CancellationToken.None);
            if (bytes.AsSpan().StartsWith(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }) ||
                bytes.AsSpan().StartsWith(new byte[] { 255, 216, 255 }))
            {
                using var data = new InMemoryRandomAccessStream();
                using (var output = data.AsStreamForWrite())
                {
                    await output.WriteAsync(bytes);
                    await output.FlushAsync();
                    data.Seek(0);
                    var image = new BitmapImage { DecodePixelWidth = 900 };
                    await image.SetSourceAsync(data);
                    preview = new Image { Source = image, MaxHeight = 420 };
                }
            }
            else
            {
                try
                {
                    string text = new UTF8Encoding(false, true).GetString(bytes);
                    if (!text.Contains('\0'))
                        preview = new TextBlock { Text = text.Length > 40_000 ? text[..40_000] + "…" : text, TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true };
                }
                catch (DecoderFallbackException) { }
            }
        }
        if (windowClosed) return;
        var dialog = new ContentDialog
        {
            XamlRoot = Root.XamlRoot, Title = file.Name, CloseButtonText = "Close preview",
            PrimaryButtonText = file.Size <= WslComputer.SandboxFileLimit ? "Save a copy" : "",
            Content = new ScrollViewer { Content = preview, MaxHeight = 420 }
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary) await SaveSandboxFile(file);
    }
}
