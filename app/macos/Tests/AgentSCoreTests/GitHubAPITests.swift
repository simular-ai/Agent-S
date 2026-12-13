import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import Testing
@testable import AgentSCore

struct GitHubAPITests {
    @Test func repositoryNamesRejectURLAndPathInjection() throws {
        let repository = try #require(GitHubRepository("Some-Owner/.github"))
        #expect(repository.fullName == "some-owner/.github")
        #expect(repository.url.absoluteString == "https://github.com/some-owner/.github")
        for value in ["owner/..", "owner/%2e%2e", "owner/repo?q=1", "owner//repo", "https://github.com/owner/repo"] {
            #expect(GitHubRepository(value) == nil)
        }
    }

    @Test func readsRecentIssuesAndPullRequestsFromGitHub() async throws {
        let repository = try #require(GitHubRepository("owner/repo"))
        let client = GitHubClient(token: "example") { request in
            #expect(request.httpMethod == "GET")
            #expect(request.value(forHTTPHeaderField: "Authorization") == "Bearer example")
            let url = try #require(request.url)
            #expect(url.absoluteString == "https://api.github.com/repos/owner/repo/issues?state=all&sort=updated&per_page=10")
            let data = Data("""
                [
                  {"number": 3, "title": "Bug report", "body": "Steps here", "state": "open", "user": {"login": "reporter"}},
                  {"number": 4, "title": "Fix", "state": "closed", "pull_request": {"merged_at": "2026-12-01T08:00:00Z"}}
                ]
                """.utf8)
            return (data, try Self.response(url, status: 200))
        }
        let result = try await client.context(in: repository)
        #expect(result.contains("Issue #3 · open · @reporter"))
        #expect(result.contains("https://github.com/owner/repo/issues/3\nSteps here"))
        #expect(result.contains("Pull request #4 · merged"))
        #expect(result.contains("https://github.com/owner/repo/pull/4"))
    }

    @Test func readsOneEntryAndSurfacesAccessFailure() async throws {
        let repository = try #require(GitHubRepository("owner/repo"))
        let client = GitHubClient(token: "example") { request in
            let url = try #require(request.url)
            #expect(url.absoluteString == "https://api.github.com/repos/owner/repo/issues/42")
            return (Data(), try Self.response(url, status: 404))
        }
        do {
            _ = try await client.context(in: repository, number: 42)
            Issue.record("Expected an access failure")
        } catch GitHubClient.Failure.http(let status) {
            #expect(status == 404)
        }
    }

    @Test func actionItemSearchRejectsIncompleteResults() async throws {
        let repository = try #require(GitHubRepository("owner/repo"))
        let client = GitHubClient(token: "example") { request in
            let url = try #require(request.url)
            #expect(url.path == "/search/issues")
            let data = Data(#"{"total_count":0,"incomplete_results":true,"items":[]}"#.utf8)
            return (data, try Self.response(url, status: 200))
        }
        do {
            _ = try await client.actionItems(in: repository, for: "reviewer")
            Issue.record("Expected the incomplete search to fail")
        } catch GitHubClient.Failure.incompleteSearch {
        }
    }

    @Test func actionItemSearchHonorsGitHubRateLimit() async throws {
        let repository = try #require(GitHubRepository("owner/repo"))
        let earliestRetry = Date.now.addingTimeInterval(120)
        let client = GitHubClient(token: "example") { request in
            let url = try #require(request.url)
            let response = try #require(HTTPURLResponse(url: url, statusCode: 403, httpVersion: nil,
                                                        headerFields: ["Retry-After": "120"]))
            return (Data(), response)
        }
        do {
            _ = try await client.actionItems(in: repository, for: "reviewer")
            Issue.record("Expected GitHub to throttle the search")
        } catch GitHubClient.Failure.rateLimited(let until) {
            #expect(until >= earliestRetry)
        }
    }

    private static func response(_ url: URL, status: Int) throws -> HTTPURLResponse {
        try #require(HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil))
    }
}
