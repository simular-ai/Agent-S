using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.ApplicationModel.DataTransfer;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private async Task OpenGitHubContext()
    {
        var body = new StackPanel { Spacing = 8, MinWidth = 320 };
        var repositories = new StackPanel { Spacing = 4 };
        var organization = new TextBox
        {
            Header = "Organization (optional)",
            PlaceholderText = "e.g. simular-ai; blank for your own repositories",
            Text = GitHubContextTools.Organization() ?? "",
        };
        var organizationHelp = Muted("");
        var token = new PasswordBox { Header = "Fine-grained personal access token" };
        var tokenLink = new HyperlinkButton { Content = "Create a fine-grained token" };
        var connect = new Button { Content = "Connect" };
        var disconnect = new Button { Content = "Disconnect and remove repositories" };
        var repository = new ComboBox
        {
            Header = "Repository", PlaceholderText = "owner/name", IsEditable = true, IsTextSearchEnabled = true,
        };
        var repositoryHelp = Muted("");
        var add = new Button { Content = "Add repository" };
        var status = new TextBlock { TextWrapping = TextWrapping.Wrap };
        var progress = new ProgressRing { Width = 18, Height = 18, IsActive = false };
        bool connected = Secrets.ReadGitHub() is not null;
        body.Children.Add(Muted("Start a new Codex or DeepSeek chat on This PC or Simular Box after connecting. When the agent reads GitHub, issue and pull request text is sent to its model provider."));
        var help = Muted("Grant read-only access to Issues and Pull requests. Windows Credential Locker stores the token.");
        foreach (var item in new UIElement[] { organization, organizationHelp, help, tokenLink, token, connect, repositories, repository, repositoryHelp, add, disconnect, status, progress })
            body.Children.Add(item);

        var dialog = new ContentDialog
        {
            Title = "GitHub context", CloseButtonText = "Done", XamlRoot = Root.XamlRoot,
            Content = new ScrollViewer { Content = body, MaxHeight = 480 },
        };
        using var lifetime = new CancellationTokenSource();
        dialog.Closed += (_, _) => { token.Password = ""; lifetime.Cancel(); };

        // A fine-grained token reads only what its own owner can see, so an organization's private
        // repositories need a token that organization owns, not the person's own account.
        void UpdateTokenPage()
        {
            string named = organization.Text.Trim();
            bool valid = named.Length == 0 || GitHubTokenPage.IsOrganization(named);
            tokenLink.NavigateUri = GitHubTokenPage.Create(valid ? named : null);
            tokenLink.Content = valid && named.Length > 0
                ? "Create a fine-grained token for " + named.ToLowerInvariant()
                : "Create a fine-grained token";
            tokenLink.IsEnabled = valid;
            organizationHelp.Text = !valid
                ? "Organization logins use letters, numbers and hyphens, so check the name."
                : named.Length > 0
                    ? $"The token's resource owner is {named.ToLowerInvariant()}, so it can read that organization's repositories. Select only the repositories you want, with read-only Issues and pull requests."
                    : "Name an organization to create its token: an organization's private repositories need a token the organization owns, not your own account. Blank creates a personal token.";
            repository.PlaceholderText = valid && named.Length > 0 ? named.ToLowerInvariant() + "/name" : "owner/name";
        }
        organization.TextChanged += (_, _) => UpdateTokenPage();

        // GitHub shows a new token once, beside a copy button, so whoever copied it should not have to
        // paste it by hand: the dialog watches the clipboard while it is the one asking for a token.
        var clipboard = dialog.DispatcherQueue.CreateTimer();
        clipboard.Interval = TimeSpan.FromMilliseconds(700);
        clipboard.IsRepeating = true;
        clipboard.Tick += async (_, _) =>
        {
            if (connected || token.Password.Length > 0) { clipboard.Stop(); return; }
            string copied;
            try { copied = (await Clipboard.GetContent().GetTextAsync()).Trim(); }
            catch (Exception error) when (error is System.Runtime.InteropServices.COMException or UnauthorizedAccessException) { return; }
            if (!GitHubContextClient.IsFineGrainedToken(copied)) return;
            clipboard.Stop();
            token.Password = copied;
            status.Text = "Found a fine-grained token on your clipboard. Connect to use it.";
            connect.Focus(FocusState.Programmatic);
        };
        dialog.Opened += (_, _) => clipboard.Start();
        dialog.Closed += (_, _) => clipboard.Stop();

        // The token knows which repositories it can read, so adding one is picking from a list instead of
        // typing owner/name and learning from a 404 that the token belonged to the wrong owner.
        async Task LoadRepositories(CancellationToken cancellation)
        {
            if (Secrets.ReadGitHub() is not { } key) return;
            GitHubRepository[] found;
            try { found = await new GitHubContextClient(key).Repositories(cancellation); }
            catch (Exception error) when (error is GitHubContextException or HttpRequestException or OperationCanceledException
                or System.Text.Json.JsonException or System.Runtime.InteropServices.COMException) { return; }
            if (cancellation.IsCancellationRequested) return;
            string owner = GitHubTokenPage.IsOrganization(organization.Text.Trim()) ? organization.Text.Trim().ToLowerInvariant() : "";
            string[] names = found.Select(repo => repo.Name)
                .Where(name => owner.Length == 0 || name.StartsWith(owner + "/", StringComparison.Ordinal))
                .Distinct().Order().ToArray();
            repository.ItemsSource = names.Length == 0 ? null : names;
            repositoryHelp.Text = names.Length == 0
                ? "The token can't read any repository yet. Create the token with the repositories you need, or type owner/name."
                : names.Length == 1
                    ? "The token reads one repository. Pick it, or type another as owner/name."
                    : $"The token reads {names.Length} repositories. Pick one, or type another as owner/name.";
        }

        void Refresh()
        {
            var connectState = connected ? Visibility.Collapsed : Visibility.Visible;
            var addState = connected ? Visibility.Visible : Visibility.Collapsed;
            token.Visibility = tokenLink.Visibility = connect.Visibility = help.Visibility
                = organization.Visibility = organizationHelp.Visibility = connectState;
            disconnect.Visibility = repository.Visibility = repositoryHelp.Visibility = add.Visibility
                = repositories.Visibility = addState;
            repositories.Children.Clear();
            foreach (var configured in GitHubContextTools.Repositories())
            {
                var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
                row.Children.Add(new HyperlinkButton { Content = configured.Name, NavigateUri = configured.Url });
                var remove = new Button { Content = "Remove" };
                Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(remove, "Remove " + configured.Name);
                remove.Click += (_, _) =>
                {
                    if (progress.IsActive) return;
                    GitHubContextTools.Save(GitHubContextTools.Repositories().Where(item => item != configured));
                    status.Text = "";
                    Refresh();
                };
                row.Children.Add(remove);
                repositories.Children.Add(row);
            }
        }

        async Task Update(Func<CancellationToken, Task> change)
        {
            if (progress.IsActive) return;
            body.IsHitTestVisible = false;
            token.IsEnabled = connect.IsEnabled = repository.IsEnabled = add.IsEnabled = disconnect.IsEnabled = false;
            foreach (var row in repositories.Children.OfType<StackPanel>()) row.IsHitTestVisible = false;
            progress.IsActive = true;
            status.Text = "";
            try { await change(lifetime.Token); }
            catch (Exception error) when (error is GitHubContextException or HttpRequestException or OperationCanceledException
                or System.Text.Json.JsonException or System.Runtime.InteropServices.COMException)
            {
                if (!lifetime.IsCancellationRequested) status.Text = GitHubContextTools.Error(error);
            }
            finally
            {
                if (!lifetime.IsCancellationRequested)
                {
                    progress.IsActive = false;
                    token.IsEnabled = connect.IsEnabled = repository.IsEnabled = add.IsEnabled = disconnect.IsEnabled = true;
                    body.IsHitTestVisible = true;
                    Refresh();
                }
            }
        }

        connect.Click += async (_, _) => await Update(async cancellation =>
        {
            string key = token.Password.Trim();
            token.Password = "";
            if (!GitHubContextClient.IsFineGrainedToken(key))
                throw new GitHubContextException("Enter a fine-grained GitHub token beginning with github_pat_.");
            string createdFor = GitHubTokenPage.IsOrganization(organization.Text.Trim())
                ? organization.Text.Trim().ToLowerInvariant() : "";
            string login = await new GitHubContextClient(key).Login(cancellation);
            cancellation.ThrowIfCancellationRequested();
            Secrets.SaveGitHub(key);
            GitHubContextTools.SaveOrganization(createdFor);
            GitHubContextTools.Save([]);
            connected = true;
            status.Text = createdFor.Length > 0 ? $"Connected as @{login}, with a token for {createdFor}" : "Connected as @" + login;
            await LoadRepositories(cancellation);
        });

        add.Click += async (_, _) => await Update(async cancellation =>
        {
            var parsed = GitHubRepository.Parse(repository.Text)
                ?? throw new GitHubContextException("Enter a GitHub repository as owner/name.");
            var configured = GitHubContextTools.Repositories();
            if (configured.Contains(parsed)) { repository.Text = ""; return; }
            if (configured.Length >= 100) throw new GitHubContextException("Remove a repository before adding another.");
            var key = Secrets.ReadGitHub() ?? throw new GitHubContextException("Reconnect GitHub before adding a repository.");
            await new GitHubContextClient(key).Check(parsed, cancellation);
            cancellation.ThrowIfCancellationRequested();
            GitHubContextTools.Save(configured.Append(parsed));
            repository.Text = "";
        });

        disconnect.Click += async (_, _) => await Update(_ =>
        {
            Secrets.DeleteGitHub();
            GitHubContextTools.Save([]);
            connected = false;
            return Task.CompletedTask;
        });

        UpdateTokenPage();
        Refresh();
        if (connected) _ = LoadRepositories(lifetime.Token);
        await dialog.ShowAsync();
    }
}
