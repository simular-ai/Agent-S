using System.Diagnostics;
using System.Text;
using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private Expander SubscriptionWeeklyUsageSection(Conversation owner)
    {
        var provider = owner.Provider;
        var harness = provider == ModelProvider.CodexAccount ? "Codex" : "Claude";
        var target = owner.Target;
        var status = new TextBlock { TextWrapping = TextWrapping.Wrap };
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetAutomationId(status, $"{harness}WeeklyUsageStatus");
        var refresh = new Button { Content = "Refresh usage" };
        var content = new StackPanel { Spacing = 8 };
        content.Children.Add(status);
        content.Children.Add(refresh);
        var section = Section("Weekly usage", content, false, _ => { }, $"{harness}WeeklyUsage");

        async Task RefreshUsage()
        {
            if (!refresh.IsEnabled) return;
            refresh.IsEnabled = false;
            status.Text = $"Checking {provider.AccountName()} usage…";
            try
            {
                var usage = provider == ModelProvider.CodexAccount ? await CodexWeeklyUsage.Read(target) : await LoadClaudeWeeklyUsage(target);
                if (windowClosed) return;
                status.Text = usage is null
                    ? $"Weekly usage is unavailable. Check your {provider.AccountName()} sign-in or update the CLI."
                    : $"{usage.UsedPercent}% used · Resets {usage.ResetsAt.ToLocalTime():ddd, MMM d 'at' t}";
            }
            catch (Exception error) when (error is PrivateComputerException or IOException or UnauthorizedAccessException or System.ComponentModel.Win32Exception or System.Text.Json.JsonException)
            {
                if (!windowClosed) status.Text = error is PrivateComputerException ? error.Message : "Couldn't check weekly usage.";
            }
            finally { if (!windowClosed) refresh.IsEnabled = true; }
        }

        section.Expanding += async (_, _) => await RefreshUsage();
        refresh.Click += async (_, _) => await RefreshUsage();
        return section;
    }

    private static async Task<SubscriptionWeeklyUsage?> LoadClaudeWeeklyUsage(ConversationTarget target)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        var token = timeout.Token;
        ProcessStartInfo start;
        try
        {
            if (target == ConversationTarget.Private)
            {
                if (!await WslComputer.SandboxFilesAvailable(token))
                    throw new PrivateComputerException("Turn on the Private computer to check its Claude Code usage.");
                start = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "wsl.exe"));
                foreach (var argument in WslComputer.AsAgent("/bin/bash", "-c", SandboxAccount.ClaudeUsageCommand.Replace("\r\n", "\n")))
                    start.ArgumentList.Add(argument);
            }
            else
            {
                start = ThisPcRunner.ClaudeStartInfo();
                ThisPcAccount.ConfigureClaudeTurn(start);
                start.WorkingDirectory = ThisPcAccount.ClaudeProfile;
                start.Environment["TZ"] = "UTC";
                start.Environment["LC_ALL"] = "C";
                foreach (string argument in ClaudeUsageProbe.Arguments) start.ArgumentList.Add(argument);
            }

            start.CreateNoWindow = true;
            start.UseShellExecute = false;
            start.RedirectStandardInput = start.RedirectStandardOutput = start.RedirectStandardError = true;
            start.StandardInputEncoding = new UTF8Encoding(false);
            start.StandardOutputEncoding = Encoding.UTF8;

            using var process = Process.Start(start) ?? throw new PrivateComputerException("Couldn't start Claude Code.");
            var errors = process.StandardError.BaseStream.CopyToAsync(Stream.Null, token);
            try { return await ClaudeUsageProbe.Read(process.StandardOutput, process.StandardInput, DateTimeOffset.UtcNow, token); }
            finally
            {
                try { if (!process.HasExited) process.Kill(entireProcessTree: true); }
                catch (InvalidOperationException) { }
                try { await errors; }
                catch (OperationCanceledException) { }
            }
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested)
        { throw new PrivateComputerException("Claude Code didn't return weekly usage in time."); }
    }
}
