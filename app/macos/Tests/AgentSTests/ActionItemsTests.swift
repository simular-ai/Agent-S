import AppKit
@testable import AgentSCore
import CoreML
import Foundation
import SwiftUI
import Testing
import Vision
@testable import AgentS

@MainActor
@Test func actionItemsPersistAndAnInterruptedApprovalCannotRunAgain() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("action-items.json")
    let queue = ActionItems(file: file)
    let url = try #require(URL(string: "https://mail.google.com/mail/u/0/#inbox/example"))
    let source = try #require(ActionItem.Source(author: "Maya", quote: "Could you send the agenda?", url: url))
    var item = ActionItem(title: "Send agenda", proposedAction: "Reply with the agenda", sources: [source])
    #expect(queue.add(item))
    #expect(queue.add(ActionItem(title: item.title, proposedAction: item.proposedAction, sources: [source])))
    #expect(queue.items == [item])

    item.state = .inProgress
    #expect(queue.update(item, from: .pending))
    #expect(!queue.update(item, from: .pending))

    let reopened = ActionItems(file: file)
    #expect(reopened.items.first?.state == .unconfirmed)
    #expect(!reopened.update(item, from: .pending))

    item.state = .sent(url)
    queue.finish(item)
    #expect(ActionItems(file: file).items.first?.state == .sent(url))
}

@MainActor
@Test func automaticSlackSuggestionsDeduplicateAcrossSyncsAndRestarts() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("action-items.json")
    let queue = ActionItems(file: file)
    let identity = SlackIdentity(team: "Team", user: "Reviewer", userID: "U1", teamID: "T1")
    let message = SlackMessage(channel: "C1", ts: "1735689600.000100", user: "U2", author: "Ana",
                               text: "<@U1> could you review the deck?")
    let discovered = try #require(ActionItem(slackMessage: message, identity: identity, title: "Review the deck"))
    let manual = try #require(ActionItem(slackMessage: message, identity: identity, title: "Reply in #design"))
    let other = SlackMessage(channel: "C2", ts: message.ts, user: "U2", author: "Ana", text: message.text)
    let differentChannel = try #require(ActionItem(slackMessage: other, identity: identity, title: discovered.title))
    let permalink = try #require(URL(string: "https://example.slack.com/archives/C2/p1735689600000100"))
    let source = try #require(ActionItem.Source(author: "Ana", quote: other.text, url: permalink))
    let previouslyAdded = ActionItem(title: "Read the deck", proposedAction: "", sources: [source])

    #expect(queue.add(previouslyAdded))
    queue.reconcileSlack(.init(pending: [], suggestions: [discovered, discovered, differentChannel],
                               addressedPaths: [], pendingPaths: [], repliedMessageIDs: []), as: identity)
    #expect(queue.items == [discovered, previouslyAdded])
    #expect(queue.contains(manual))
    #expect(queue.add(manual))
    var dismissed = discovered
    dismissed.state = .dismissed
    #expect(queue.update(dismissed, from: .pending))

    let reopened = ActionItems(file: file)
    reopened.reconcileSlack(.init(pending: [], suggestions: [manual, differentChannel],
                                  addressedPaths: [permalink.path], pendingPaths: [], repliedMessageIDs: []), as: identity)
    #expect(reopened.items.first == dismissed)
    #expect(reopened.items.last?.slackAddressed == true)
    #expect(reopened.dismissedSlackPaths(as: identity) == [try #require(discovered.sources.first).url.path])
    #expect(ActionItems(file: file).items.last?.slackAddressed == true)

    reopened.reconcileSlack(.init(pending: [], suggestions: [], addressedPaths: [],
                                  pendingPaths: [permalink.path], repliedMessageIDs: []), as: identity)
    #expect(reopened.items == [dismissed, previouslyAdded])
}


@MainActor
@Test func githubRequestsDeduplicateAndMoveToHistoryWhenResolved() async throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("action-items.json")
    let queue = ActionItems(file: file)
    let repository = try #require(GitHubRepository("owner/repo"))
    let otherRepository = try #require(GitHubRepository("owner/other"))
    let client = GitHubClient(token: "example") { request in
        let url = try #require(request.url)
        let query = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?
            .first(where: { $0.name == "q" })?.value)
        #expect(url.path == "/search/issues")
        let entry: String
        switch query {
        case "repo:owner/repo is:open assignee:reviewer":
            entry = """
                {"number":3,"title":"Fix the example","state":"open","user":{"login":"maintainer"}}
                """
        case "repo:owner/repo is:open is:pr review-requested:reviewer":
            entry = """
                {"number":4,"title":"Improve the example","state":"open","pull_request":{},
                "body":"Review the example changes.","updated_at":"2026-12-01T08:00:00Z"}
                """
        default:
            Issue.record("Unexpected search query")
            entry = "{}"
        }
        let data = Data("""
            {"total_count":1,"incomplete_results":false,"items":[\(entry)]}
            """.utf8)
        return (data, try #require(HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)))
    }

    let first = try await client.actionItems(in: repository, for: "reviewer")
    let issue = try #require(first.first)
    var review = try #require(first.last)
    #expect(issue.sources.first?.url.absoluteString == "https://github.com/owner/repo/issues/3")
    #expect(review.sources.first?.url.absoluteString == "https://github.com/owner/repo/pull/4")
    #expect(review.newestMessageDate != nil)
    #expect(queue.reconcileGitHub([repository: first], account: "reviewer") == 2)
    #expect(ActionItemsList(items: queue.items, computers: []).items(matching: .github).count == 2)
    review.state = .dismissed
    #expect(queue.update(review, from: .pending))
    let reopened = ActionItems(file: file)
    let repeatPoll = try await client.actionItems(in: repository, for: "reviewer")
    #expect(reopened.reconcileGitHub([repository: repeatPoll], account: "reviewer") == 0)
    #expect(reopened.items.contains(review))

    // Missing repositories and other accounts can't resolve previously synced requests.
    #expect(reopened.reconcileGitHub([otherRepository: []], account: "reviewer") == 0)
    #expect(reopened.reconcileGitHub([repository: []], account: "other") == 0)
    #expect(ActionItemsList(items: reopened.items, computers: []).count == 1)
    #expect(reopened.reconcileGitHub([repository: []], account: "reviewer") == 0)
    #expect(ActionItemsList(items: reopened.items, computers: []).count == 0)
    #expect(reopened.reconcileGitHub([repository: repeatPoll], account: "reviewer") == 2)
    #expect(ActionItemsList(items: reopened.items, computers: []).count == 2)
}

@MainActor
@Test(.enabled(if: ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true",
               "Offscreen bitmap rendering and Vision text recognition need a window server. See PR #473."))
func groupActionItemsShowComputerWorkAndSharedRequestsWithOneCount() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: directory) }
    let queue = ActionItems(file: directory.appendingPathComponent("action-items.json"))
    let gmailURL = try #require(URL(string: "https://mail.google.com/mail/u/0/#inbox/example"))
    let slackURL = try #require(URL(string: "https://example.slack.com/archives/C1/p1735689600000100"))
    let gmail = try #require(ActionItem.Source(author: "Maya", quote: "Please send the agenda.", url: gmailURL))
    let slack = try #require(ActionItem.Source(author: "Sam", quote: "Please review the proposal.", url: slackURL))
    let shared = ActionItem(title: "Send agenda", proposedAction: "", sources: [gmail])
    var addressed = ActionItem(title: "Review proposal", proposedAction: "", sources: [slack])
    addressed.state = .dismissed
    try #require(queue.add(shared))
    try #require(queue.add(addressed))

    let agent = AgentSession(config: AgentConfig(name: "Test agent", privacy: .thisMac, harness: .codex,
                                                provider: .codexAccount, ollamaModel: "", openRouterModel: ""))
    var memory = AgentMemory()
    try memory.saveUserNote(kind: .activeWork, text: "Check the build")
    let computer = ComputerActionItems(agent: agent, notes: memory.notes, approvals: [], computerName: "This Mac")
    let list = ActionItemsList(items: queue.items, computers: [computer])
    #expect(list.count == queue.items.count - 1 + memory.notes.count)
    #expect(list.items(matching: .gmail) == [shared])
    #expect(list.items(matching: .slack) == [addressed])
    #expect(list.computers(matching: .computer(.thisMac)).flatMap(\.notes) == memory.notes)
    #expect(list.items(matching: .computer(.thisMac)).isEmpty)

    let runtime = SlackRuntime(directory: directory, actionItems: queue)
    let roomID = UUID()
    let host = NSHostingView(rootView: VStack {
        ChatSidebarControls(selection: .actionItems, group: true, tabs: [.actionItems],
                            actionItemCount: list.count, select: { _ in })
        ActionItemsView(queue: queue, slack: runtime, ask: { _ in }, discover: {},
                        list: list, roomID: roomID)
    }.frame(width: 520, height: 720).background(.white).environment(\.colorScheme, .light))
    let window = NSWindow(contentRect: NSRect(x: -4000, y: -4000, width: 520, height: 720),
                          styleMask: .borderless, backing: .buffered, defer: false)
    window.contentView = host
    defer { window.contentView = nil }
    host.layoutSubtreeIfNeeded()

    let bitmap = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
    host.cacheDisplay(in: host.bounds, to: bitmap)
    let image = try #require(bitmap.cgImage)
    let request = VNRecognizeTextRequest()
    request.recognitionLanguages = ["en-US"]
    for (stage, devices) in try request.supportedComputeStageDevices {
        let cpu = devices.first {
            if case .cpu = $0 { return true }
            return false
        }
        if let cpu {
            request.setComputeDevice(cpu, for: stage)
        }
    }
    try VNImageRequestHandler(cgImage: image).perform([request])
    let visibleText = request.results?.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n") ?? ""
    #expect(visibleText.contains("Check the build"))
    #expect(visibleText.contains("Send agenda"))
    #expect(visibleText.contains("Action Items (\(list.count))"))
}
