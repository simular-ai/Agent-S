import Testing
@testable import AgentS

/// The conversation opens Computer and Action Items directly. The panel also offers Tasks and group Memory.
@MainActor
struct SidebarTabsTests {
    @Test func theConversationHeaderOffersActionItemsBesideComputer() {
        #expect(ChatSidebarTab.headerTabs == [.computer, .actionItems])
    }

    @Test func thePanelOffersEveryTabItCanShow() {
        #expect(ChatSidebarTab.agentTabs == [.computer, .tasks, .actionItems])
        #expect(ChatSidebarTab.groupTabs == [.computer, .tasks, .memory, .actionItems])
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
