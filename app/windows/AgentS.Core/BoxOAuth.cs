using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace AgentS.Core;

public sealed record BoxCredential(string ClientId, Uri RegistrationEndpoint, Uri TokenEndpoint,
    string AccessToken, string? RefreshToken, DateTimeOffset? ExpiresAt);

public sealed class BoxOAuth(HttpClient? transport = null)
{
    private static readonly Uri resource = new(Box.McpUrl);
    private static readonly int[] ports = [48321, 48322, 48323, 48324];
    private static readonly string[] redirects = ports.Select(port => $"http://127.0.0.1:{port}/callback").ToArray();
    private static readonly HttpClient defaultTransport = new(new SocketsHttpHandler { AllowAutoRedirect = false })
    {
        Timeout = TimeSpan.FromSeconds(30),
    };

    public async Task<BoxCredential> SignIn(Func<Uri, Task<bool>> openBrowser, BoxCredential? previous,
        CancellationToken cancellation)
    {
        var metadata = await Discover(cancellation);
        var registration = ReadEndpoint(metadata, "registration_endpoint");
        var token = ReadEndpoint(metadata, "token_endpoint");
        var authorization = ReadEndpoint(metadata, "authorization_endpoint");
        var client = previous?.RegistrationEndpoint == registration ? previous.ClientId : await Register(registration, cancellation);
        try
        {
            return await Authorize(authorization, token, registration, client, openBrowser, cancellation);
        }
        catch (BoxException error) when (error.StatusCode == HttpStatusCode.Unauthorized && previous?.ClientId == client)
        {
            client = await Register(registration, cancellation);
            return await Authorize(authorization, token, registration, client, openBrowser, cancellation);
        }
    }

    public Task<BoxCredential> Refresh(BoxCredential credential, CancellationToken cancellation) =>
        Exchange(credential.TokenEndpoint, credential.RegistrationEndpoint, credential.ClientId, new()
        {
            ["grant_type"] = "refresh_token",
            ["refresh_token"] = credential.RefreshToken ?? throw Reconnect(),
        }, credential.RefreshToken, cancellation);

    private async Task<JsonElement> Discover(CancellationToken cancellation)
    {
        var protectedUrl = new Uri(resource, "/.well-known/oauth-protected-resource" + resource.AbsolutePath);
        using var protectedResponse = await Send(HttpMethod.Get, protectedUrl, null, cancellation);
        Uri? issuer = null;
        if (protectedResponse.IsSuccessStatusCode)
            issuer = await ReadIssuer(protectedResponse, cancellation);
        else
        {
            using var probe = await Send(HttpMethod.Post, resource, JsonContent.Create(new
            {
                jsonrpc = "2.0", id = 1, method = "initialize",
                @params = new { protocolVersion = "2025-06-18", capabilities = new { }, clientInfo = new { name = "Agent S", version = "1" } },
            }), cancellation);
            if (probe.StatusCode == HttpStatusCode.Unauthorized)
            {
                var match = Regex.Match(string.Join(", ", probe.Headers.WwwAuthenticate), "resource_metadata=\"([^\"]+)\"");
                if (match.Success && Uri.TryCreate(match.Groups[1].Value, UriKind.Absolute, out var location))
                {
                    using var response = await Send(HttpMethod.Get, location, null, cancellation);
                    if (response.IsSuccessStatusCode) issuer = await ReadIssuer(response, cancellation);
                }
            }
        }

        var root = new Uri(issuer ?? resource, "/.well-known/oauth-authorization-server");
        var suffix = issuer is null || issuer.AbsolutePath == "/" ? "" : issuer.AbsolutePath;
        using var discovery = await Send(HttpMethod.Get, new Uri(root.AbsoluteUri + suffix), null, cancellation);
        JsonElement metadata;
        if (discovery.StatusCode == HttpStatusCode.NotFound && suffix.Length > 0)
        {
            using var fallback = await Send(HttpMethod.Get, root, null, cancellation);
            metadata = await ReadSuccess(fallback, cancellation);
        }
        else metadata = await ReadSuccess(discovery, cancellation);
        var discoveredIssuer = ReadEndpoint(metadata, "issuer");
        if (issuer is not null && issuer != discoveredIssuer) throw Invalid();
        return metadata;
    }

    private static async Task<Uri> ReadIssuer(HttpResponseMessage response, CancellationToken cancellation)
    {
        var metadata = await ReadSuccess(response, cancellation);
        if (ReadEndpoint(metadata, "resource") != resource ||
            !metadata.TryGetProperty("authorization_servers", out var servers) || servers.ValueKind != JsonValueKind.Array)
            throw Invalid();
        foreach (var server in servers.EnumerateArray())
            if (server.ValueKind == JsonValueKind.String && Uri.TryCreate(server.GetString(), UriKind.Absolute, out var issuer)
                && Trusted(issuer) && issuer.Query.Length == 0) return issuer;
        throw Invalid();
    }

    private async Task<string> Register(Uri endpoint, CancellationToken cancellation)
    {
        using var response = await Send(HttpMethod.Post, endpoint, JsonContent.Create(new
        {
            client_name = "Agent S", application_type = "native",
            redirect_uris = redirects, token_endpoint_auth_method = "none",
            response_types = new[] { "code" }, grant_types = new[] { "authorization_code", "refresh_token" },
        }), cancellation);
        var metadata = await ReadSuccess(response, cancellation);
        return ReadString(metadata, "client_id") is { Length: > 0 } id ? id : throw Invalid();
    }

    private async Task<BoxCredential> Authorize(Uri authorization, Uri token, Uri registration, string client,
        Func<Uri, Task<bool>> openBrowser, CancellationToken cancellation)
    {
        var state = Base64Url(RandomNumberGenerator.GetBytes(32));
        var verifier = Base64Url(RandomNumberGenerator.GetBytes(32));
        using var callback = StartCallback(state);
        string redirect = $"http://127.0.0.1:{callback.Port}/callback";
        var query = new Dictionary<string, string>
        {
            ["response_type"] = "code", ["client_id"] = client, ["redirect_uri"] = redirect,
            ["resource"] = resource.AbsoluteUri, ["scope"] = "boxes connect openid email", ["state"] = state,
            ["code_challenge"] = Base64Url(SHA256.HashData(Encoding.ASCII.GetBytes(verifier))),
            ["code_challenge_method"] = "S256",
        };
        var existing = ParseQuery(authorization.Query.TrimStart('?')).Where(pair => !query.ContainsKey(pair.Key));
        var target = new UriBuilder(authorization)
        {
            Query = string.Join("&", existing.Concat(query).Select(pair =>
                $"{Uri.EscapeDataString(pair.Key)}={Uri.EscapeDataString(pair.Value)}")),
        }.Uri;
        cancellation.ThrowIfCancellationRequested();
        if (!await openBrowser(target)) throw new BoxException("Could not open the browser for Simular Box sign-in.");
        var code = await callback.Result.Task.WaitAsync(TimeSpan.FromMinutes(10), cancellation);
        if (code is null) throw new OperationCanceledException();
        return await Exchange(token, registration, client, new()
        {
            ["grant_type"] = "authorization_code", ["code"] = code, ["code_verifier"] = verifier,
            ["redirect_uri"] = redirect,
        }, null, cancellation);
    }

    private static Callback StartCallback(string state)
    {
        foreach (int port in ports)
        {
            var callback = new Callback(port, state);
            try { callback.Start(); return callback; }
            catch (SocketException) { callback.Dispose(); }
        }
        throw new BoxException("Could not open a local port for Simular Box sign-in.");
    }

    private async Task<BoxCredential> Exchange(Uri token, Uri registration, string client,
        Dictionary<string, string> values, string? previousRefreshToken, CancellationToken cancellation)
    {
        values["client_id"] = client;
        values["resource"] = resource.AbsoluteUri;
        using var response = await Send(HttpMethod.Post, token, new FormUrlEncodedContent(values), cancellation);
        var body = await ReadObject(response, cancellation);
        if (!response.IsSuccessStatusCode)
        {
            throw ReadString(body, "error") switch
            {
                "invalid_client" => new BoxException("Reconnect Simular Box in Accounts.", HttpStatusCode.Unauthorized),
                "invalid_grant" => Reconnect(),
                _ => new BoxException("Simular Box could not complete sign-in. Try again."),
            };
        }
        var accessToken = ReadString(body, "access_token");
        if (!string.Equals(ReadString(body, "token_type"), "Bearer", StringComparison.OrdinalIgnoreCase)
            || string.IsNullOrEmpty(accessToken) || accessToken.Any(c => c <= ' ' || c >= 127))
            throw Invalid();
        DateTimeOffset? expires = null;
        if (body.TryGetProperty("expires_in", out var lifetime))
        {
            if (lifetime.ValueKind != JsonValueKind.Number || !lifetime.TryGetDouble(out double seconds)
                || !double.IsFinite(seconds) || seconds <= 0 || seconds > TimeSpan.FromDays(36500).TotalSeconds)
                throw Invalid();
            expires = DateTimeOffset.UtcNow.AddSeconds(seconds);
        }
        var refresh = ReadString(body, "refresh_token");
        return new(client, registration, token, accessToken, string.IsNullOrEmpty(refresh) ? previousRefreshToken : refresh, expires);
    }

    private async Task<HttpResponseMessage> Send(HttpMethod method, Uri endpoint, HttpContent? content,
        CancellationToken cancellation)
    {
        using var request = new HttpRequestMessage(method, endpoint) { Content = content };
        if (!Trusted(endpoint)) throw Invalid();
        request.Headers.Accept.ParseAdd("application/json");
        if (endpoint == resource) request.Headers.Accept.ParseAdd("text/event-stream");
        return await (transport ?? defaultTransport).SendAsync(request, cancellation);
    }

    private static async Task<JsonElement> ReadSuccess(HttpResponseMessage response, CancellationToken cancellation)
    {
        if (!response.IsSuccessStatusCode) throw Invalid();
        return await ReadObject(response, cancellation);
    }

    private static async Task<JsonElement> ReadObject(HttpResponseMessage response, CancellationToken cancellation)
    {
        try
        {
            var body = await response.Content.ReadFromJsonAsync<JsonElement>(cancellation);
            return body.ValueKind == JsonValueKind.Object ? body : throw Invalid();
        }
        catch (JsonException) { throw Invalid(); }
    }

    private static Uri ReadEndpoint(JsonElement body, string name) =>
        Uri.TryCreate(ReadString(body, name), UriKind.Absolute, out var endpoint) && Trusted(endpoint) ? endpoint : throw Invalid();

    private static string? ReadString(JsonElement body, string name) =>
        body.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static bool Trusted(Uri uri) => uri.IsAbsoluteUri && uri.Scheme == Uri.UriSchemeHttps && uri.Port == 443
        && uri.UserInfo.Length == 0 && uri.Fragment.Length == 0
        && (uri.Host == "box.simular.ai" || uri.Host.EndsWith(".box.simular.ai", StringComparison.Ordinal));

    private static BoxException Invalid() => new("Simular Box returned an invalid sign-in response.");
    private static BoxException Reconnect() => new("Reconnect Simular Box in Accounts.", HttpStatusCode.Forbidden);
    private static string Base64Url(byte[] value) => Convert.ToBase64String(value).TrimEnd('=').Replace('+', '-').Replace('/', '_');

    private static IEnumerable<KeyValuePair<string, string>> ParseQuery(string query)
    {
        foreach (var pair in query.Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            var parts = pair.Split('=', 2);
            yield return new(WebUtility.UrlDecode(parts[0]), parts.Length == 2 ? WebUtility.UrlDecode(parts[1]) : "");
        }
    }

    private sealed class Callback(int port, string state) : LoopbackServer(port)
    {
        public TaskCompletionSource<string?> Result { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        protected override async Task Serve(NetworkStream stream, CancellationToken cancellation)
        {
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
            deadline.CancelAfter(TimeSpan.FromSeconds(5));
            var request = await LoopbackRequest.Read(stream, 0, deadline.Token);
            if (request?.Method != "GET" || !request.Path.StartsWith("/callback?", StringComparison.Ordinal)
                || request.Path.Contains('#') || request.Headers.Count(h => h.Name.Equals("Host", StringComparison.OrdinalIgnoreCase)) != 1
                || request.Header("Host") != $"127.0.0.1:{Port}" || string.IsNullOrWhiteSpace(request.Header("User-Agent")))
                return;
            var values = ParseQuery(request.Path["/callback?".Length..]).ToLookup(pair => pair.Key, pair => pair.Value);
            bool matched = values["state"].SequenceEqual([state]);
            var codes = values["code"].ToArray();
            var errors = values["error"].ToArray();
            bool success = errors.Length == 0 && codes is [{ Length: > 0 }];
            bool valid = matched && (success || (errors.Length == 1 && codes.Length == 0));
            try
            {
                await LoopbackRequest.Respond(stream, valid ? 200 : 400,
                    valid ? "Return to Agent S. You can close this tab." : "Invalid sign-in callback.",
                    cancellation: deadline.Token, extraHeaders: "Cache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n");
            }
            finally
            {
                if (matched && success) Result.TrySetResult(codes[0]);
                else if (valid && errors[0] == "access_denied") Result.TrySetResult(null);
                else if (valid) Result.TrySetException(new BoxException("Simular Box could not complete sign-in. Try again."));
            }
        }
    }
}
