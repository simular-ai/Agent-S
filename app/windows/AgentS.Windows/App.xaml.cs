using AgentS.Core;
using Microsoft.UI.Xaml;

namespace AgentS.Windows;

public partial class App : Application
{
    private MainWindow? window;
    public App()
    {
        // Opt-in startup-only diagnostics for the credential-free Windows CI smoke run.
        // Leave the exception unhandled: the smoke check must fail on a startup crash.
        UnhandledException += (_, args) =>
        {
            WriteStartupFailure(args.Exception);
            try
            {
                var log = Path.Combine(AppIdentity.LocalFolder, "crash.log");
                File.AppendAllText(log, $"{DateTimeOffset.Now:u}\n{args.Exception}\n\n");
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        };
        // Keep the embedded Sai screen's browser data in the user profile, not next to the executable.
        Environment.SetEnvironmentVariable("WEBVIEW2_USER_DATA_FOLDER", Path.Combine(AppIdentity.LocalFolder, "WebView2"));
        try { InitializeComponent(); }
        catch (Exception error) { WriteStartupFailure(error); throw; }
    }
    private bool startup = true;
    private void WriteStartupFailure(Exception error)
    {
        if (!startup || Environment.GetEnvironmentVariable("AGENT_S_STARTUP_DIAGNOSTICS") is not { } path) return;
        var text = error.ToString();
        foreach (System.Collections.DictionaryEntry detail in error.Data)
            if (detail.Value is string value) text += $"\n{detail.Key}: {value}";
        try { File.WriteAllText(path, text); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }
    /// <summary>The shared core (agents-core), started once and kept for the session; null until it starts.</summary>
    internal static SharedCoreClient? Core { get; private set; }

    /// <summary>Starts the core off the UI thread and loads its harness rules; without it, the rules keep their fallback.</summary>
    private static void StartCore() => _ = Task.Run(async () =>
    {
        var core = new SharedCoreClient();
        Core = core;
        await HarnessRules.Load(core);
    });

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        try
        {
            window = new MainWindow();
            window.Activate();
            startup = false;
            StartCore();
        }
        catch (Exception error) { WriteStartupFailure(error); throw; }
    }
}
