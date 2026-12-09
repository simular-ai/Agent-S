import AgentSCore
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
