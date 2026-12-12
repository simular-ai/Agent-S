using AgentS.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Automation.Peers;
using Microsoft.UI.Xaml.Controls;

namespace AgentS.Windows;

public sealed partial class MainWindow
{
    private FrameworkElement BoxSignInPanel(CancellationToken dialogClosed, Action connectionChanged, bool allowDisconnect)
    {
        var panel = new StackPanel { Spacing = 6 };
        var status = Muted("");
        AutomationProperties.SetLiveSetting(status, AutomationLiveSetting.Polite);
        var signIn = new Button();
        var disconnect = new Button { Content = "Disconnect browser sign-in" };
        AutomationProperties.SetAutomationId(signIn, "BoxBrowserSignIn");
        AutomationProperties.SetAutomationId(disconnect, "BoxBrowserDisconnect");

        bool pending = false;
        CancellationTokenSource? request = null;
        void Render(string message = "")
        {
            bool signedIn = BoxAccount.SignedIn;
            signIn.Content = pending ? "Cancel Box sign-in" : signedIn ? "Reconnect Simular Box" : "Sign in to Simular Box";
            disconnect.Visibility = allowDisconnect && signedIn && !pending ? Visibility.Visible : Visibility.Collapsed;
            status.Text = message.Length > 0 ? message : signedIn ? "Browser sign-in saved." : "";
            status.Visibility = status.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        signIn.Click += async (_, _) =>
        {
            if (pending) { request?.Cancel(); return; }
            using var attempt = CancellationTokenSource.CreateLinkedTokenSource(dialogClosed);
            request = attempt;
            pending = true;
            Render("Complete sign-in in your browser, then return to Agent S.");
            string message = "";
            try
            {
                await BoxAccount.SignIn(attempt.Token);
                connectionChanged();
            }
            catch (OperationCanceledException) when (attempt.IsCancellationRequested) { }
            catch (OperationCanceledException) { message = "Box sign-in canceled or timed out. Try again."; }
            catch (TimeoutException) { message = "Box sign-in timed out. Try again."; }
            catch (HttpRequestException) { message = "Could not reach Simular Box. Check your connection and try again."; }
            catch (BoxException error) { message = error.Message; }
            catch (System.Runtime.InteropServices.COMException) { message = "Could not open the browser for Box sign-in."; }
            finally
            {
                request = null;
                pending = false;
                if (!dialogClosed.IsCancellationRequested) Render(message);
            }
        };
        disconnect.Click += async (_, _) =>
        {
            signIn.IsEnabled = disconnect.IsEnabled = false;
            string message = "";
            try
            {
                await BoxAccount.Disconnect();
                connectionChanged();
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                message = "Could not remove the saved Box sign-in. Try again.";
            }
            finally
            {
                signIn.IsEnabled = disconnect.IsEnabled = true;
                if (!dialogClosed.IsCancellationRequested) Render(message);
            }
        };

        panel.Children.Add(signIn);
        panel.Children.Add(disconnect);
        panel.Children.Add(status);
        Render();
        return panel;
    }

    private void BoxConnectionChanged()
    {
        if (windowClosed) return;
        BoxAccount.NoteConnectionChanged();
        boxConnectionRevision++;
        // A different Box account or key must not take over a running turn or a pending task
        // approval: stopping the Box turns denies their waits, as macOS's connection identity does.
        foreach (var turn in turns.Values.Where(t => t.Owner.Target == ConversationTarget.Box).ToArray())
        {
            turn.Stopped = true;
            turn.StopReason = "The Simular Box connection changed";
            turn.Cancellation.Cancel();
        }
        // Queued follow-ups must not run on the new account either ("Stop & send" included).
        foreach (var (_, queue) in followUps.Where(pair => pair.Key.Target == ConversationTarget.Box).ToArray())
        {
            queue.Paused = true;
            queue.Forced = null;
        }
        RenderQueue();
        if (!IsBox) return;
        boxState = null;
        Controls();
        _ = RefreshBoxScreen();
    }
}
