using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private static ModelProvider SelectedProvider(ComboBox picker) =>
        Enum.GetValues<ModelProvider>().FirstOrDefault(provider => provider.DisplayName() == picker.SelectedItem as string);

    private static void SetProviderChoices(ComboBox picker, PrivateHarness? harness, ModelProvider preferred)
    {
        var choices = ModelProviders.Choices(harness);
        var labels = choices.Select(provider => provider.DisplayName()).ToArray();
        if (picker.ItemsSource is not string[] current || !current.SequenceEqual(labels)) picker.ItemsSource = labels;
        picker.SelectedItem = (choices.Contains(preferred) ? preferred : ModelProvider.Ollama).DisplayName();
    }
}

internal sealed class HarnessAccountPanel : StackPanel
{
    private readonly TextBlock status = new() { TextWrapping = TextWrapping.Wrap };
    private readonly Button signIn = new() { Content = "Sign in" };
    private ModelProvider provider = ModelProvider.Ollama;
    private int revision;
    private readonly bool sandbox;
    private bool available;

    public bool SignedIn { get; private set; }
    public event Action? Changed;

    public HarnessAccountPanel(bool sandbox = false)
    {
        this.sandbox = sandbox;
        Spacing = 8;
        Visibility = Visibility.Collapsed;
        Children.Add(status);
        Children.Add(signIn);
        signIn.Click += async (_, _) => await Update(signingIn: true);
    }

    public void ShowProvider(ModelProvider selection)
    {
        bool ready = !sandbox || HarnessRunner.Supported;
        if (provider == selection && available == ready) return;
        available = ready;
        provider = selection;
        revision++;
        SignedIn = false;
        Visibility = provider.UsesAccount() ? Visibility.Visible : Visibility.Collapsed;
        if (provider.UsesAccount()) _ = Update(signingIn: false);
    }

    private async Task Update(bool signingIn)
    {
        var selection = provider;
        int request = ++revision;
        signIn.IsEnabled = false;
        signIn.Visibility = Visibility.Visible;
        status.Text = signingIn ? "Complete sign-in in your browser and the sign-in window." : "Checking sign-in…";
        if (sandbox && !available)
        {
            status.Text = "Set up the WSL Private computer to sign in.";
            return;
        }
        if (!sandbox && selection.AccountHarness() is { } harness && ThisPcRunner.Missing(harness) is { } missing)
        {
            status.Text = missing;
            return;
        }
        try
        {
            if (signingIn)
            {
                if (sandbox)
                {
                    await HarnessRunner.SignIn(selection, new Progress<string>(line =>
                    {
                        if (request == revision) status.Text = line;
                    }));
                }
                else await ThisPcAccount.SignIn(selection);
            }
            bool signedIn = sandbox ? await HarnessRunner.IsAccountSignedIn(selection) : await ThisPcAccount.IsSignedIn(selection);
            if (request != revision) return;
            SignedIn = signedIn;
            status.Text = signedIn ? $"Signed in to your {selection.AccountName()}." : $"Sign in to your {selection.AccountName()} to chat.";
            signIn.Visibility = signedIn ? Visibility.Collapsed : Visibility.Visible;
            signIn.IsEnabled = !signedIn;
            Changed?.Invoke();
        }
        catch (Exception error) when (error is PrivateComputerException or System.ComponentModel.Win32Exception or IOException or UnauthorizedAccessException)
        {
            if (request != revision) return;
            status.Text = error is PrivateComputerException ? error.Message : $"Could not open {selection.AccountName()} sign-in.";
            signIn.IsEnabled = true;
        }
    }
}
