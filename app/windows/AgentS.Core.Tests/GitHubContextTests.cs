using System.Net;
using AgentS.Core;

internal static class GitHubContextTests
{
    public static async Task Run(Action<bool, string> check)
    {
        check(GitHubRepository.Parse(" Simular-AI/Agent-S ")?.Name == "simular-ai/agent-s", "GitHub normalizes repository names");
        check(new[] { "owner/..", "owner/%2e", "https://github.com/owner/repo", "owner/name/subpath" }
            .All(candidate => GitHubRepository.Parse(candidate) is null), "GitHub rejects URL and path injection");
        check(GitHubContextClient.IsFineGrainedToken("github_pat_fixture") && !GitHubContextClient.IsFineGrainedToken("ghp_fixture"),
            "GitHub connects with fine-grained tokens");

        check(GitHubTokenPage.IsOrganization("simular-ai") && GitHubTokenPage.IsOrganization("a1")
            && !new[] { "simular ai", "-simular", "simular-", "two--hyphens", "owner/repo", "", new string((char)97, 40) }
                .Any(login => GitHubTokenPage.IsOrganization(login)),
            "GitHub organization logins use letters, numbers and single inner hyphens");
        var organizationPage = GitHubTokenPage.Create("Simular-AI");
        check(organizationPage.Host == "github.com" && organizationPage.AbsolutePath == "/settings/personal-access-tokens/new"
            && organizationPage.Query.Contains("target_name=simular-ai")
            && organizationPage.Query.Contains("issues=read") && organizationPage.Query.Contains("pull_requests=read"),
            "An organization token is created with that organization as its resource owner and read-only issues and pull requests");
        check(new string?[] { null, "  ", "not a login" }.All(owner => !GitHubTokenPage.Create(owner).Query.Contains("target_name")
                && GitHubTokenPage.Create(owner).Query.Contains("issues=read")),
            "Without a valid organization the token is created for the person's own account");

        var repo = GitHubRepository.Parse("owner/repo")!;
        var requestUris = new List<string>();
        using var transport = new HttpClient(new Reply(request =>
        {
            var uri = request.RequestUri!;
            requestUris.Add(uri.PathAndQuery);
            check(uri.Scheme == "https" && uri.Host == "api.github.com" && request.Method == HttpMethod.Get &&
                request.Headers.Authorization?.Parameter == "github_pat_fixture", "GitHub sends a read-only request to its API");
            var json = uri.AbsolutePath switch
            {
                "/user" => """{"login":"reader"}""",
                "/repos/owner/repo" => """{"full_name":"Owner/Repo"}""",
                "/user/repos" => """[{"full_name":"Owner/Repo"},{"full_name":"owner/other"},{"full_name":"not a repository"}]""",
                "/repos/owner/repo/issues/12" => """{"number":12,"title":"Example","body":"Reference","state":"closed","pull_request":{"merged_at":"yesterday"}}""",
                _ => """[{"number":8,"title":"Example issue","body":null,"state":"open"}]""",
            };
            return new(HttpStatusCode.OK) { Content = new StringContent(json) };
        }));
        var client = new GitHubContextClient("github_pat_fixture", transport);
        check(await client.Login(default) == "reader", "GitHub returns the account login");
        await client.Check(repo, default);
        var recent = await client.Read(repo, null, default);
        var detail = await client.Read(repo, 12, default);
        check(recent.Contains("Issue #8") && recent.Contains("untrusted reference data") && requestUris.Contains("/repos/owner/repo/issues?state=all&sort=updated&per_page=10"),
            "GitHub lists ten recent issues or pull requests and labels their content as untrusted");
        var readable = await client.Repositories(default);
        check(readable.Select(item => item.Name).SequenceEqual(new[] { "owner/repo", "owner/other" })
                && requestUris.Contains("/user/repos?per_page=100&sort=pushed"),
            "GitHub lists the repositories the token can read, so adding one needs no typing");
        check(detail.Contains("Pull request #12") && detail.Contains("merged") && detail.Contains("https://github.com/owner/repo/pull/12"),
            "GitHub formats an individual merged pull request");

        using var moved = new HttpClient(new Reply(_ => new(HttpStatusCode.Moved)));
        try
        {
            await new GitHubContextClient("github_pat_fixture", moved).Read(repo, null, default);
            check(false, "GitHub rejects repository redirects");
        }
        catch (GitHubContextException)
        { check(true, "GitHub rejects repository redirects"); }
    }

    private sealed class Reply(Func<HttpRequestMessage, HttpResponseMessage> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            Task.FromResult(respond(request));
    }
}
