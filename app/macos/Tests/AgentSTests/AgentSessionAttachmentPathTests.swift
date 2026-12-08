import Foundation
import Testing
@testable import AgentS

struct AgentSessionAttachmentPathTests {
    private let macPath = "/Users/ang/notes.txt"
    private let guestPath = "/home/sai/work/agent-s-attachments/B/0/report.pdf"

    @Test func thisMacFollowUpKeepsTheFilesFromTheAttachmentTurn() {
        // Attachment turn: the Mac paths are this turn's files and are remembered.
        let turn = AgentSession.turnAttachmentPaths(
            usesMacFiles: true, attachmentPaths: [], earlierPaths: [],
            macPaths: [macPath], staged: [], stagedAreLocal: false)
        #expect(turn.current == [macPath])
        #expect(turn.earlier.isEmpty)
        #expect(turn.remembered == [macPath])
        #expect(turn.rememberedAreLocal)

        // Text-only follow-up: the earlier files are still named, and nothing is staged again.
        let followUp = AgentSession.turnAttachmentPaths(
            usesMacFiles: true, attachmentPaths: [], earlierPaths: [macPath],
            macPaths: [], staged: [macPath], stagedAreLocal: true)
        #expect(followUp.current.isEmpty)
        #expect(followUp.earlier == [macPath])
        #expect(followUp.remembered == [macPath])
    }

    @Test func earlierFilesAreDroppedOnAnotherComputer() {
        // The paths were staged on a guest, so a turn on This Mac can't read them.
        let turn = AgentSession.turnAttachmentPaths(
            usesMacFiles: true, attachmentPaths: [], earlierPaths: [guestPath],
            macPaths: [], staged: [guestPath], stagedAreLocal: false)
        #expect(turn.current.isEmpty)
        #expect(turn.earlier.isEmpty)
        // Nothing is cleared: the stored paths stay until a turn on their own computer replaces them.
        #expect(turn.remembered == [guestPath])
    }

    @Test func aGuestFollowUpKeepsItsEarlierPaths() {
        let turn = AgentSession.turnAttachmentPaths(
            usesMacFiles: false, attachmentPaths: [], earlierPaths: [guestPath],
            macPaths: [macPath], staged: [guestPath], stagedAreLocal: false)
        #expect(turn.current.isEmpty)
        #expect(turn.earlier == [guestPath])
    }

    @Test func twoCloudComputersAreDifferentDestinations() {
        var first = AgentConfig(name: "A", privacy: .remote, harness: .claudeCode, provider: .claudeAccount,
                                ollamaModel: "", openRouterModel: "")
        first.cloudComputer = .sai
        first.saiMachine = "machine-one"
        var second = first
        second.saiMachine = "machine-two"
        #expect(first.attachmentDestination != second.attachmentDestination)

        let local = AgentConfig(name: "L", privacy: .localVM, harness: .deepSeek, provider: .openRouter,
                                ollamaModel: "", openRouterModel: "")
        var localPeer = local
        localPeer.name = "L2"
        #expect(local.attachmentDestination == localPeer.attachmentDestination)
        #expect(local.attachmentDestination != first.attachmentDestination)
    }
}
