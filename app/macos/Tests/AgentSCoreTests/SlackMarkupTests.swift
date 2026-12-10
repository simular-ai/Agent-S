import AgentSCore
import Foundation
import Testing

/// What a Slack card draws: links you can click, mentions with real names, and folded text.
struct SlackMarkupTests {
    @Test func aLabeledLinkBecomesItsLabelAndABareOneItsURL() {
        let text = "wireframe <https://claude.ai/artifact/SKp45|claude.ai/artifact/…> and <https://finance.yahoo.com/a>"
        let runs = SlackMarkup.runs(text)
        #expect(runs == [
            .text("wireframe "),
            .link(label: "claude.ai/artifact/…", url: URL(string: "https://claude.ai/artifact/SKp45")!),
            .text(" and "),
            .link(label: "https://finance.yahoo.com/a", url: URL(string: "https://finance.yahoo.com/a")!),
        ])
        #expect(SlackMarkup.plain(text) == "wireframe claude.ai/artifact/… and https://finance.yahoo.com/a")
    }

    @Test func aMentionShowsTheNameItWasGivenAndTheIDOtherwise() {
        let names = ["U06PSP9S554": "Alex Kim", "U018A4MT3QW": "Bo Chen"]
        #expect(SlackMarkup.runs("<!here> <@U06PSP9S554> <@U018A4MT3QW> look", names: names)
                == [.text("@here @Alex Kim @Bo Chen look")])
        #expect(SlackMarkup.plain("<@U999>", names: names) == "@U999")
    }

    @Test func channelReferencesAndMailLinksStayReadable() {
        #expect(SlackMarkup.plain("<#C1|simular-branding> please") == "#simular-branding please")
        #expect(SlackMarkup.plain("<mailto:ana@example.com|ana@example.com>") == "ana@example.com")
        #expect(SlackMarkup.plain("<https://slack.com|>") == "https://slack.com")
    }

    @Test func textThatOnlyLooksLikeMarkupIsKept() {
        #expect(SlackMarkup.plain("2 < 3 and <not a link>") == "2 < 3 and <not a link>")
        #expect(SlackMarkup.plain("use &lt;html&gt; &amp; more") == "use <html> & more")
    }

    @Test func emphasisIsStyledAndItsMarkersAreDroppedInPlainText() {
        #expect(SlackMarkup.segments("*bold* _italic_ ~gone~ `code`").map(\.marker) == ["*", nil, "_", nil, "~", nil, "`"])
        #expect(SlackMarkup.plain("*bold* and _italic_") == "bold and italic")
        #expect(SlackMarkup.plain("2 * 3 * 4") == "2 * 3 * 4")
        #expect(SlackMarkup.plain("a *unclosed") == "a *unclosed")
    }

    @Test func theAttributedTextCarriesWorkingLinks() {
        let attributed = SlackMarkup.attributed("see <https://agent-s.ai|the site>", names: [:])
        #expect(String(attributed.characters) == "see the site")
        let links = attributed.runs.compactMap { $0[AttributeScopes.FoundationAttributes.LinkAttribute.self] }
        #expect(links.map(\.absoluteString) == ["https://agent-s.ai"])
    }

    @Test func attributedTextKeepsEmphasisAsStyledRuns() {
        let attributed = SlackMarkup.attributed("*now*")
        let intents = attributed.runs.compactMap {
            $0[AttributeScopes.FoundationAttributes.InlinePresentationIntentAttribute.self]
        }
        #expect(intents == [.stronglyEmphasized])
    }
}

struct SlackUserDirectoryTests {
    private let members = """
    {"ok": true, "members": [
      {"id": "U1", "name": "ana", "real_name": "Ana Ruiz", "profile": {"display_name": "Ana", "real_name": "Ana Ruiz"}},
      {"id": "U2", "name": "bo", "real_name": "Bo Chen", "profile": {"display_name": "", "real_name": "Bo Chen"}},
      {"id": "U3", "name": "gone", "deleted": true, "profile": {"display_name": "Gone"}},
      {"id": "U4", "name": "", "profile": {}}
    ]}
    """

    @Test func peopleAreDecodedWithTheNameACardShouldShow() throws {
        let users = try SlackAPI.users(from: Data(members.utf8))
        #expect(users.map(\.id) == ["U1", "U2"])
        #expect(users.map(\.label) == ["Ana", "Bo Chen"])
        #expect(SlackAPI.names(of: users) == ["U1": "Ana", "U2": "Bo Chen"])
    }

    @Test func theNameLookupSurvivesARelaunch() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("agent-s-slack-people-\(UUID().uuidString)")
        let inbox = SlackInbox(directory: directory)
        try await inbox.recordNames(["U1": "Ana"])
        let reopened = SlackInbox(directory: directory)
        #expect(await reopened.knownNames() == ["U1": "Ana"])
        #expect(await reopened.name(for: "U1") == "Ana")
        try await reopened.clear()
        #expect(await reopened.knownNames().isEmpty)
    }

    @Test func aDigestNamesTheAuthorAndDropsTheMarkup() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("agent-s-slack-digest-\(UUID().uuidString)")
        let inbox = SlackInbox(directory: directory)
        try await inbox.track(SlackChannel(id: "C1", name: "general"))
        try await inbox.recordNames(["U09Q41419DY": "Alex", "U2": "Bo"])
        try await inbox.append([SlackMessage(channel: "C1", ts: "1735689600.000100",
                                             user: "U09Q41419DY", author: "U09Q41419DY",
                                             text: "*Wireframe* for <@U2>: <https://agent-s.ai|site>")],
                               now: Date(timeIntervalSince1970: 1_735_689_000))
        #expect(await inbox.digest().contains("2025-01-01 00:00 Alex: Wireframe for @Bo: site"))
    }
}
