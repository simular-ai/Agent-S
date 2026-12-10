import Testing
@testable import AgentS

@MainActor
struct ContextPanelTests {
    @Test func theChannelListIsCappedSoItCannotStretchThePanel() {
        #expect(SlackPanelLayout.channelListMaxHeight > 0)
        #expect(SlackPanelLayout.channelListMaxHeight <= 320)
    }
}
