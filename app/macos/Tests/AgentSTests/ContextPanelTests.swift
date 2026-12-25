import Testing
@testable import AgentS

@MainActor
struct ContextPanelTests {
    @Test func contextSectionsExcludeTheSlackFeed() {
        #expect(ContextPanel.Section.allCases.map(\.rawValue) == ["Gmail", "GitHub", "Settings"])
    }

    @Test func theChannelListIsCappedSoItCannotStretchThePanel() {
        #expect(SlackPanelLayout.channelListMaxHeight > 0)
        #expect(SlackPanelLayout.channelListMaxHeight <= 320)
    }
}
