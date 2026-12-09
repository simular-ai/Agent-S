import Testing
@testable import AgentS

/// The conversation opens Computer and Context directly. The panel also offers Tasks and group Memory.
@MainActor
struct SidebarTabsTests {
    @Test func theConversationHeaderOffersComputerAndContext() {
        #expect(ChatSidebarTab.headerTabs == [.computer, .context])
    }

    @Test func thePanelOffersEveryTabItCanShow() {
        #expect(ChatSidebarTab.agentTabs == [.computer, .tasks, .context])
        #expect(ChatSidebarTab.groupTabs == [.computer, .tasks, .memory, .context])
        // Assignment memory belongs to a group, so a single agent never gets that tab.
        #expect(!ChatSidebarTab.agentTabs.contains(.memory))
    }

    @Test func theMemoryTabKeepsTheBrainItHadInTheHeader() {
        #expect(ChatSidebarTab.memory.symbol == "brain")
        #expect(ChatSidebarTab(rawValue: "Memory") == .memory)
        #expect(ChatSidebarTab.memory.rawValue == "Memory")
    }

    @Test func everyTabDrawsAndCanBeStored() {
        for tab in ChatSidebarTab.allCases {
            #expect(!tab.symbol.isEmpty)
            #expect(ChatSidebarTab(rawValue: tab.rawValue) == tab)
        }
    }
}
