import AgentSCore
import Foundation
import Testing
@testable import AgentS

struct SandboxAttachmentPathTests {
    @Test func stagedFilesLiveInTheHarnessWorkingDirectory() {
        #expect(ChatAttachments.sandboxDirectory(guestUser: "sai") == "/home/sai/work/agent-s-attachments")
    }

    @Test func requestWithoutAnyPathsIsUnchanged() {
        #expect(ChatAttachments.prompt("hello", paths: []) == "hello")
        #expect(ChatAttachments.prompt("hello", paths: [], earlierPaths: []) == "hello")
    }

    @Test func currentTurnPathsKeepTheirOriginalWording() {
        let prompt = ChatAttachments.prompt("summarise", paths: ["/home/sai/work/agent-s-attachments/B/0/notes.txt"])
        #expect(prompt.contains("Files attached by the user are available on this computer"))
        #expect(!prompt.contains("earlier in this conversation"))
        #expect(prompt.contains(#"- "/home/sai/work/agent-s-attachments/B/0/notes.txt""#))
    }

    @Test func followUpTurnStillCarriesEarlierAttachmentPaths() {
        let prompt = ChatAttachments.prompt("now run it in the vm", paths: [],
                                            earlierPaths: ["/home/sai/work/agent-s-attachments/A/0/report.pdf"])
        #expect(prompt.hasPrefix("now run it in the vm\n\n"))
        #expect(prompt.contains("attached earlier in this conversation"))
        #expect(prompt.contains(#"- "/home/sai/work/agent-s-attachments/A/0/report.pdf""#))
    }

    @Test func stagedPathsAccumulateWithoutDuplicatesAndStayBounded() {
        var paths: [String] = []
        paths = ChatAttachments.retaining(["/a"], in: paths)
        paths = ChatAttachments.retaining(["/a", "/b"], in: paths)
        #expect(paths == ["/a", "/b"])

        let many = (0 ..< 60).map { "/p\($0)" }
        let bounded = ChatAttachments.retaining(many, in: [])
        #expect(bounded.count == 40)
        #expect(bounded.last == "/p59")
    }

    @Test func streamingPluginMatchesTheStagedPathLayout() {
        let source = DeepSeekStreamingPlugin.source
        #expect(source.contains("work\\/agent-s-attachments"))
        #expect(!source.contains("\\.agent-s-attachments"))
    }
}
