import Testing
@testable import AgentS

/// The sidebar's controls: one Computer button in the conversation header, and the rest as tabs
/// in the panel's own header.
@MainActor
struct SidebarTabsTests {
    @Test func theConversationHeaderOffersOnlyTheComputer() {
        #expect(ChatSidebarTab.headerTabs == [.computer])
    }

    @Test func thePanelOffersEveryTabItCanShow() {
        #expect(ChatSidebarTab.agentTabs == [.computer, .tasks])
        #expect(ChatSidebarTab.groupTabs == [.computer, .tasks, .memory])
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
