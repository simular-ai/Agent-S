import Testing
@testable import AgentS

/// The Slack panel keeps the feed and the channel setup apart, and the channel list cannot stretch it.
@MainActor
struct SlackContextPanelTests {
    @Test func aConnectedWorkspaceWithMessagesOpensOnTheFeed() {
        #expect(SlackContextSection.initial(isConnected: true, hasMessages: true) == .messages)
    }

    @Test func setupComesFirstWhenThereIsNothingToRead() {
        #expect(SlackContextSection.initial(isConnected: true, hasMessages: false) == .settings)
        #expect(SlackContextSection.initial(isConnected: false, hasMessages: false) == .settings)
        // Messages cannot outlive the connection, so a disconnected workspace still opens on setup.
        #expect(SlackContextSection.initial(isConnected: false, hasMessages: true) == .settings)
    }

    @Test func theChannelListIsCappedSoItCannotStretchThePanel() {
        #expect(SlackPanelLayout.channelListMaxHeight > 0)
        #expect(SlackPanelLayout.channelListMaxHeight <= 320)
    }

    @Test func bothSectionsDescribeThemselves() {
        for part in SlackContextSection.allCases {
            #expect(!part.symbol.isEmpty)
            #expect(!part.rawValue.isEmpty)
            #expect(SlackContextSection(rawValue: part.rawValue) == part)
        }
    }
}
