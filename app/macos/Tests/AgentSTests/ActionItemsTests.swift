@testable import AgentSCore
import Foundation
import Testing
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
                               addressedPaths: [], pendingPaths: []), as: identity)
    #expect(queue.items == [discovered, previouslyAdded])
    #expect(queue.contains(manual))
    #expect(queue.add(manual))
    var dismissed = discovered
    dismissed.state = .dismissed
    #expect(queue.update(dismissed, from: .pending))

    let reopened = ActionItems(file: file)
    reopened.reconcileSlack(.init(pending: [], suggestions: [manual, differentChannel],
                                  addressedPaths: [permalink.path], pendingPaths: []), as: identity)
    #expect(reopened.items.first == dismissed)
    #expect(reopened.items.last?.slackAddressed == true)
    #expect(reopened.dismissedSlackPaths(as: identity) == [try #require(discovered.sources.first).url.path])
    #expect(ActionItems(file: file).items.last?.slackAddressed == true)

    reopened.reconcileSlack(.init(pending: [], suggestions: [], addressedPaths: [],
                                  pendingPaths: [permalink.path]), as: identity)
    #expect(reopened.items == [dismissed, previouslyAdded])
}
