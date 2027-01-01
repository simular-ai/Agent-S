using System.Text.Json;
using AgentS.Core;
using global::Windows.Security.Cryptography;
using global::Windows.Security.Cryptography.DataProtection;
using global::Windows.System;

namespace AgentS.Windows;

internal static class BoxAccount
{
    private static readonly string path = Path.Combine(AppIdentity.LocalFolder, "box-account.dat");
    private static readonly SemaphoreSlim gate = new(1, 1);
    private static readonly SemaphoreSlim signInGate = new(1, 1);
    private static readonly BoxOAuth oauth = new();

    private static volatile bool ended;
    private static long generation;

    public static bool SignedIn => !ended && File.Exists(path);
    public static bool Connected => SignedIn || Secrets.ReadBox() is not null;

    /// <summary>Changes whenever the active Box connection changes, so a turn can refuse a different account or key.</summary>
    public static long Generation => Interlocked.Read(ref generation);

    /// <summary>Raised when a saved browser session ends without going through the sign-in UI (a rejected or expired refresh).</summary>
    public static event Action? Changed;

    public static async Task SignIn(CancellationToken cancellation)
    {
        await signInGate.WaitAsync(cancellation);
        try
        {
            BoxCredential? previous;
            await gate.WaitAsync(cancellation);
            try { previous = await Read(cancellation); }
            finally { gate.Release(); }

            var credential = await oauth.SignIn(async uri => await Launcher.LaunchUriAsync(uri), previous, cancellation);
            await gate.WaitAsync(cancellation);
            try { await Save(credential, cancellation); }
            finally { gate.Release(); }
        }
        finally { signInGate.Release(); }
    }

    public static async Task Disconnect()
    {
        await signInGate.WaitAsync();
        try
        {
            await gate.WaitAsync();
            try { File.Delete(path); }
            finally { gate.Release(); }
        }
        finally { signInGate.Release(); }
    }

    public static async Task<string> Token(CancellationToken cancellation)
    {
        await gate.WaitAsync(cancellation);
        try
        {
            if (await Read(cancellation) is { } credential)
            {
                var now = DateTimeOffset.UtcNow;
                if (credential.ExpiresAt is null || credential.ExpiresAt > now.AddMinutes(1))
                    return credential.AccessToken;
                if (credential.RefreshToken is not null)
                {
                    try { credential = await oauth.Refresh(credential, cancellation); }
                    catch (BoxException error) when (error.RequiresReconnect)
                    {
                        // As on macOS: a rejected refresh token ends the browser session, so the next
                        // request either uses the saved Box key or asks the person to reconnect.
                        EndBrowserSession();
                        return Secrets.ReadBox() ?? throw new BoxException("Reconnect Simular Box in Accounts, then send again.");
                    }
                    catch (Exception error) when (!cancellation.IsCancellationRequested
                        && error is BoxException or HttpRequestException or TaskCanceledException)
                    {
                        // A transient failure while the access token is still valid: use it rather than signing out.
                        if (credential.ExpiresAt > now) return credential.AccessToken;
                        EndBrowserSession();
                        return Secrets.ReadBox() ?? throw new BoxException("Reconnect Simular Box in Accounts, then send again.");
                    }
                    // Persist a rotated refresh token; a save failure must not be mistaken for a transient refresh.
                    await Save(credential, cancellation);
                    return credential.AccessToken;
                }
                if (credential.ExpiresAt > now) return credential.AccessToken;
                EndBrowserSession();
                return Secrets.ReadBox() ?? throw new BoxException("Reconnect Simular Box in Accounts, then send again.");
            }
            return Secrets.ReadBox() ?? throw new BoxException("Connect Simular Box in Accounts, then send again.");
        }
        finally { gate.Release(); }
    }

    /// <summary>Ends the saved browser sign-in and tells the window, so a turn cannot continue under a different key.</summary>
    private static void EndBrowserSession()
    {
        try { File.Delete(path); }
        catch (Exception deleteError) when (deleteError is IOException or UnauthorizedAccessException) { }
        // Even if the file could not be removed, stop trusting it; the next request uses the saved key or asks.
        ended = true;
        NoteConnectionChanged();
        Changed?.Invoke();
    }

    /// <summary>Records a connection change made through the sign-in UI (sign in, disconnect, key save or remove).</summary>
    internal static void NoteConnectionChanged() => Interlocked.Increment(ref generation);

    private static async Task<BoxCredential?> Read(CancellationToken cancellation)
    {
        if (!SignedIn) return null;
        try
        {
            var protectedBytes = await File.ReadAllBytesAsync(path, cancellation);
            var clear = await new DataProtectionProvider().UnprotectAsync(CryptographicBuffer.CreateFromByteArray(protectedBytes));
            CryptographicBuffer.CopyToByteArray(clear, out byte[] value);
            return JsonSerializer.Deserialize<BoxCredential>(value)
                ?? throw new BoxException("Reconnect Simular Box in Accounts.");
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException or System.Runtime.InteropServices.COMException)
        {
            throw new BoxException("Could not open the saved Simular Box sign-in. Disconnect it in Accounts and sign in again.");
        }
    }

    private static async Task Save(BoxCredential credential, CancellationToken cancellation)
    {
        try
        {
            var value = CryptographicBuffer.CreateFromByteArray(JsonSerializer.SerializeToUtf8Bytes(credential));
            var encrypted = await new DataProtectionProvider("LOCAL=user").ProtectAsync(value);
            CryptographicBuffer.CopyToByteArray(encrypted, out byte[] bytes);
            Directory.CreateDirectory(AppIdentity.LocalFolder);
            string temporary = path + ".tmp";
            try
            {
                await File.WriteAllBytesAsync(temporary, bytes, cancellation);
                cancellation.ThrowIfCancellationRequested();
                File.Move(temporary, path, true);
                ended = false;
            }
            finally { File.Delete(temporary); }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Runtime.InteropServices.COMException)
        {
            throw new BoxException("Could not save the Simular Box sign-in.");
        }
    }
}
