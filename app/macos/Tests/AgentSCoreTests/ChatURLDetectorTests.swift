import Testing
@testable import AgentSCore

@Suite("Chat web addresses")
struct ChatURLDetectorTests {
    private func links(_ text: String) -> [String] {
        ChatURLDetector.ranges(in: text).map { String(text[$0]) }
    }

    @Test func findsABareAddressInASentence() {
        #expect(links("Opened https://github.com/simular-ai/Agent-S/pull/347 for review") ==
                ["https://github.com/simular-ai/Agent-S/pull/347"])
        #expect(links("HTTP://AGENT-S.AI") == ["HTTP://AGENT-S.AI"])
        #expect(links("go to www.agent-s.ai now") == ["www.agent-s.ai"])
    }

    @Test func leavesTheSentencesPunctuationOut() {
        #expect(links("See https://agent-s.ai.") == ["https://agent-s.ai"])
        #expect(links("https://agent-s.ai, https://agent-s.ai;") == ["https://agent-s.ai", "https://agent-s.ai"])
        #expect(links("(https://agent-s.ai)") == ["https://agent-s.ai"])
        #expect(links("Say \"https://agent-s.ai\"") == ["https://agent-s.ai"])
        #expect(links("*https://agent-s.ai*") == ["https://agent-s.ai"])
        #expect(links("https://agent-s.ai!?") == ["https://agent-s.ai"])
    }

    @Test func keepsBracketsTheAddressOpened() {
        #expect(links("https://en.wikipedia.org/wiki/Swift_(programming_language)") ==
                ["https://en.wikipedia.org/wiki/Swift_(programming_language)"])
        #expect(links("(see https://en.wikipedia.org/wiki/Swift_(programming_language))") ==
                ["https://en.wikipedia.org/wiki/Swift_(programming_language)"])
    }

    @Test func keepsQueriesAndFragments() {
        #expect(links("https://agent-s.ai/run?x=1&y=2#top") == ["https://agent-s.ai/run?x=1&y=2#top"])
        #expect(links("https://agent-s.ai/path/") == ["https://agent-s.ai/path/"])
    }

    @Test func findsEveryAddressOnce() {
        #expect(links("https://a.ai/x and https://b.ai/y") == ["https://a.ai/x", "https://b.ai/y"])
        #expect(links("https://a.ai\nhttps://b.ai") == ["https://a.ai", "https://b.ai"])
        #expect(links("no addresses here") == [])
        #expect(links("") == [])
    }

    @Test func ignoresWhatIsNotAnAddress() {
        #expect(links("noththttps://x.ai") == [])
        #expect(links("snake_case_https://x.ai") == [])
        #expect(links("2 * 3 and snake_case and ~/Workspace") == [])
        #expect(links("https://") == [])
        #expect(links("https:///path") == [])
        #expect(links("www.") == [])
        #expect(links("https://agent-s") == [])
    }

    @Test func acceptsLocalAndPortAddresses() {
        #expect(links("http://127.0.0.1:8000/v1") == ["http://127.0.0.1:8000/v1"])
        #expect(links("http://localhost:3000") == ["http://localhost:3000"])
        #expect(links("http://localhost") == ["http://localhost"])
    }

    @Test func opensABareHostOverHTTPS() {
        #expect(ChatURLDetector.destination(for: "www.agent-s.ai") == "https://www.agent-s.ai")
        #expect(ChatURLDetector.destination(for: "WWW.Agent-S.ai") == "https://WWW.Agent-S.ai")
        #expect(ChatURLDetector.destination(for: "https://agent-s.ai") == "https://agent-s.ai")
        #expect(ChatURLDetector.destination(for: "http://localhost:3000") == "http://localhost:3000")
    }
}
