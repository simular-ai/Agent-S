using System.Reflection;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Velopack;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private UpdateManager? updateManager;
    private UpdateInfo? availableUpdate;
    private DispatcherTimer? updateTimer;
    private bool checkingUpdate, applyingUpdate, restartingForUpdate;
    private string? notifiedVersion;

    /// <summary>This build's version, as Settings and the update dialog show it.</summary>
    private static string CurrentVersion
    {
        get
        {
            var version = Assembly.GetExecutingAssembly().GetName().Version;
            return version is null ? "0.0.0" : $"{version.Major}.{version.Minor}.{version.Build}";
        }
    }

    private void StartUpdateChecks()
    {
        if (updateTimer is not null || !storageReady) return;
        // A development build can show the header button and its dialog without an installed release.
        if (WindowsUpdates.PreviewForDevelopment() is { } preview)
        {
            availableUpdate = preview;
            RefreshUpdateButton();
            return;
        }
        try { updateManager = WindowsUpdates.ForInstalledApp(); }
        catch (Exception error)
        {
            System.Diagnostics.Trace.TraceWarning($"Could not initialize the updater: {error}");
            return;
        }
        if (updateManager is null) return;
        updateTimer = new DispatcherTimer { Interval = TimeSpan.FromHours(6) };
        updateTimer.Tick += async (_, _) => await CheckInstalledUpdate(notify: true);
        updateTimer.Start();
        _ = CheckInstalledUpdate(notify: true);
    }

    private async Task<string> CheckInstalledUpdate(bool notify)
    {
        if (updateManager is not { } manager) return "Install Agent S to use in-app updates.";
        if (checkingUpdate || applyingUpdate) return "An update check is already in progress.";
        checkingUpdate = true;
        try
        {
            availableUpdate = await manager.CheckForUpdatesAsync();
            RefreshUpdateButton();
            if (availableUpdate is not { } update) return "Agent S is up to date.";
            var version = update.TargetFullRelease.Version.ToString();
            if (notify && notifiedVersion != version && !running && !busy)
            {
                notifiedVersion = version;
                Show($"Agent S {version} is available. Use Update available in the header to install it.", false);
            }
            return $"Agent S {version} is available.";
        }
        catch (Exception error)
        {
            System.Diagnostics.Trace.TraceWarning($"Agent S update check failed: {error}");
            return "Couldn't check for updates. Try again from Settings.";
        }
        finally { checkingUpdate = false; RefreshUpdateButton(); }
    }

    /// <summary>The chat header's persistent "Update available" button, shown while a release is waiting.</summary>
    private void RefreshUpdateButton()
    {
        if (UpdateButton is null) return;
        if (availableUpdate is not { } update)
        {
            UpdateButton.Visibility = Visibility.Collapsed;
            return;
        }
        UpdateButton.Visibility = Visibility.Visible;
        ToolTipService.SetToolTip(UpdateButton, $"{AppIdentity.Name} {update.TargetFullRelease.Version} is available");
    }

    /// <summary>
    /// "Update available": the version, the release notes and an explicit Install and restart. Installing goes
    /// through RestartWithUpdate, so it keeps the same safeguards as Settings, and a blocked install says why.
    /// </summary>
    private async void ShowUpdateDetails(object sender, RoutedEventArgs e) => await ShowUpdateDialog();

    private async Task ShowUpdateDialog()
    {
        if (availableUpdate is not { } update) return;
        var release = update.TargetFullRelease;
        var content = new StackPanel { Spacing = 10 };
        content.Children.Add(new TextBlock
        {
            Text = $"{AppIdentity.Name} {release.Version} is available. You have {CurrentVersion}.",
            TextWrapping = TextWrapping.Wrap,
        });
        if (ReleaseNotes(release) is { Length: > 0 } notes)
        {
            content.Children.Add(new TextBlock { Text = "What's new", FontWeight = Microsoft.UI.Text.FontWeights.SemiBold });
            content.Children.Add(new ScrollViewer
            {
                Content = new TextBlock { Text = notes, TextWrapping = TextWrapping.Wrap, FontSize = 13, IsTextSelectionEnabled = true },
                MaxHeight = 260,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            });
        }
        if (!CanRestartForUpdate)
            content.Children.Add(new TextBlock
            {
                Text = "Finish running and queued turns and clear any drafts before installing. Agent S restarts to apply the update.",
                Foreground = Theme("MutedText"), FontSize = 13, TextWrapping = TextWrapping.Wrap,
            });
        var dialog = new ContentDialog
        {
            Title = "Update available",
            Content = content,
            PrimaryButtonText = "Install and restart",
            IsPrimaryButtonEnabled = CanRestartForUpdate,
            CloseButtonText = "Later",
            DefaultButton = ContentDialogButton.Primary,
            XamlRoot = Root.XamlRoot,
        };
        if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        Show($"Downloading {AppIdentity.Name} {release.Version}. Agent S restarts when it's ready.", error: false);
        var result = await RestartWithUpdate();
        if (!restartingForUpdate) Show(result, error: !result.StartsWith("Restarting", StringComparison.Ordinal));
    }

    /// <summary>Velopack carries the release body as Markdown; show it as readable plain text.</summary>
    private static string ReleaseNotes(VelopackAsset release)
    {
        var lines = (release.NotesMarkdown ?? "").Replace("\r\n", "\n").Split('\n');
        var text = string.Join("\n", lines.Select(line => line.TrimStart('#').Replace("**", "").TrimEnd()));
        return text.Trim();
    }

    private bool CanRestartForUpdate =>
        storageReady && !running && !busy && !closing
        && !followUps.Values.Any(queue => queue.Items.Count != 0)
        && string.IsNullOrWhiteSpace(Composer.Text)
        && !drafts.Any(draft => draft.Key != selected && !string.IsNullOrWhiteSpace(draft.Value));

    private async Task<string> RestartWithUpdate()
    {
        if (updateManager is not { } manager || availableUpdate is not { } update || applyingUpdate)
            return "Check for updates first.";
        const string wait = "Finish your active or queued work and clear any drafts before restarting.";
        if (!CanRestartForUpdate) return wait;
        applyingUpdate = true;
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(15));
            await manager.DownloadUpdatesAsync(update, cancelToken: timeout.Token);
            if (!CanRestartForUpdate) return wait;

            // Hold the idle state until history is safely on disk and Velopack is waiting for exit.
            restartingForUpdate = busy = true;
            Controls();
            try
            {
                await store.Save(conversations);
                manager.WaitExitThenApplyUpdates(update.TargetFullRelease);
                allowClose = true;
                Close();
                return "Restarting Agent S…";
            }
            finally { if (!allowClose) { restartingForUpdate = busy = false; Controls(); } }
        }
        catch (Exception error)
        {
            System.Diagnostics.Trace.TraceWarning($"Agent S could not apply the update: {error}");
            return "Couldn't prepare the update. Agent S is still open. Try again from Settings.";
        }
        finally { applyingUpdate = false; }
    }
}
