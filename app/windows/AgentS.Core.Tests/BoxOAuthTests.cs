using System.Net;
using System.Security.Cryptography;
using System.Text;
using AgentS.Core;

internal static class BoxOAuthTests
{
    public static async Task Run(Action<bool, string> check)
    {
        using var server = new Provider();
        using var transport = new HttpClient(server);
        using var browser = new HttpClient();
        browser.DefaultRequestHeaders.UserAgent.ParseAdd("AgentSTest/1");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        var oauth = new BoxOAuth(transport);
        var credential = await oauth.SignIn(async url =>
        {
            var query = System.Web.HttpUtility.ParseQueryString(url.Query);
            var redirect = query["redirect_uri"];
            check(query["code_challenge_method"] == "S256" && query["resource"] == Box.McpUrl,
                "Box authorization requests PKCE and the MCP resource");
            check(server.Redirects?.Contains(redirect!) == true, "Box uses a registered loopback URI");
            server.Challenge = query["code_challenge"];
            using var wrongState = await browser.GetAsync(redirect + "?state=wrong&code=forged", timeout.Token);
            check(wrongState.StatusCode == HttpStatusCode.BadRequest, "Box callback refuses an unrelated state");
            using var valid = await browser.GetAsync(redirect + "?state=" + query["state"] + "&code=real%2Bcode", timeout.Token);
            check(valid.IsSuccessStatusCode && valid.Headers.CacheControl?.NoStore == true,
                "Box callback acknowledges the matching state without caching it");
            return true;
        }, null, timeout.Token);
        check(server.ValidExchange && credential.AccessToken == "access" && credential.RefreshToken == "refresh",
            "Box exchanges the matching code and verifier for a credential");

        var refreshed = await oauth.Refresh(credential, timeout.Token);
        check(server.ValidRefresh && refreshed.AccessToken == "renewed" && refreshed.RefreshToken == "refresh",
            "Box renews the credential and keeps an unchanged refresh token");

        server.Status = HttpStatusCode.BadRequest;
        server.RefreshError = true;
        try
        {
            await oauth.Refresh(refreshed, timeout.Token);
            check(false, "A rejected refresh token asks to reconnect");
        }
        catch (BoxException error)
        {
            check(error.RequiresReconnect && error.Message.Contains("Reconnect", StringComparison.Ordinal),
                "A rejected refresh token asks to reconnect");
        }
        finally { server.Status = HttpStatusCode.OK; server.RefreshError = false; }

        server.Untrusted = true;
        try
        {
            await oauth.SignIn(_ => throw new InvalidOperationException("Unexpected browser launch"), null, timeout.Token);
            check(false, "Box rejects a foreign authorization endpoint");
        }
        catch (BoxException)
        {
            check(true, "Box rejects a foreign authorization endpoint");
        }
    }

    private sealed class Provider : HttpMessageHandler
    {
        public string? Redirects, Challenge;
        public bool ValidExchange, ValidRefresh, Untrusted, RefreshError;
        public HttpStatusCode Status = HttpStatusCode.OK;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellation)
        {
            string json = request.RequestUri?.AbsolutePath switch
            {
                "/.well-known/oauth-protected-resource/mcp" =>
                    """{"resource":"https://mcp.box.simular.ai/mcp","authorization_servers":["https://box.simular.ai"]}""",
                "/.well-known/oauth-authorization-server" => Untrusted
                    ? """{"issuer":"https://box.simular.ai","authorization_endpoint":"https://box.simular.ai.example.com/auth","token_endpoint":"https://box.simular.ai/token","registration_endpoint":"https://box.simular.ai/register"}"""
                    : """{"issuer":"https://box.simular.ai","authorization_endpoint":"https://box.simular.ai/auth","token_endpoint":"https://box.simular.ai/token","registration_endpoint":"https://box.simular.ai/register"}""",
                "/register" => await Register(request, cancellation),
                "/token" => await Exchange(request, cancellation),
                _ => throw new InvalidOperationException($"Unexpected OAuth endpoint {request.RequestUri}"),
            };
            return new(Status) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
        }

        private async Task<string> Register(HttpRequestMessage request, CancellationToken cancellation)
        {
            Redirects = await request.Content!.ReadAsStringAsync(cancellation);
            return """{"client_id":"client"}""";
        }

        private async Task<string> Exchange(HttpRequestMessage request, CancellationToken cancellation)
        {
            var form = System.Web.HttpUtility.ParseQueryString(await request.Content!.ReadAsStringAsync(cancellation));
            if (form["grant_type"] == "refresh_token")
            {
                if (RefreshError) return """{"error":"invalid_grant"}""";
                ValidRefresh = form["client_id"] == "client" && form["refresh_token"] == "refresh" && form["resource"] == Box.McpUrl;
                return """{"token_type":"Bearer","access_token":"renewed","expires_in":3600}""";
            }
            var hash = SHA256.HashData(Encoding.ASCII.GetBytes(form["code_verifier"] ?? ""));
            ValidExchange = form["code"] == "real+code" && form["client_id"] == "client"
                && Convert.ToBase64String(hash).TrimEnd('=').Replace('+', '-').Replace('/', '_') == Challenge;
            return """{"token_type":"Bearer","access_token":"access","refresh_token":"refresh","expires_in":3600}""";
        }
    }
}
