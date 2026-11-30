import Foundation
import Testing
@testable import AgentSCore

@Suite("Agent profiles say what each member can do")
struct AgentProfileTests {
    private let codexDefaults = AgentProfileDefaults(
        canDo: ["Codex", "runs on This Mac", "edits files and runs shell commands"],
        goodAt: ["code", "repositories", "debugging"],
        canAccess: ["apps, files and the screen on This Mac", "full access to This Mac"])

    @Test func anUnwrittenProfileStillReadsAsAProfile() {
        let summary = AgentProfileSummary(profile: nil, defaults: codexDefaults, handle: "codex-local")
        #expect(summary.canDo == codexDefaults.canDo)
        #expect(summary.goodAt == codexDefaults.goodAt)
        #expect(summary.canAccess == codexDefaults.canAccess)
    }

    @Test func missingSettingsStillYieldReadableProfileFields() {
        let summary = AgentProfileSummary()
        #expect(summary.canDo == ["not described yet"])
        #expect(summary.goodAt == ["not described yet"])
        #expect(summary.canAccess == ["not described yet"])
        #expect(summary.benchmarks == nil)
    }

    @Test func theUsersOwnWordsWinOverTheSettings() {
        let profile = AgentProfile(canDo: "deploys the staging build", goodAt: nil, canAccess: "AWS console")
        let summary = AgentProfileSummary(profile: profile, defaults: codexDefaults, groupRole: "owns releases",
                                          handle: "codex-local")
        #expect(summary.canDo == ["deploys the staging build"])
        #expect(summary.canAccess == ["AWS console"])
        // A field left blank still follows the agent's settings.
        #expect(summary.goodAt == codexDefaults.goodAt)
        #expect(summary.groupRole == ["owns releases"])
        #expect(summary.hasWrittenGroupRole)
    }

    @Test func aMemberWithoutARoleGetsOneThatNamesItsHandle() {
        let summary = AgentProfileSummary(defaults: codexDefaults, groupRole: "  \n ", handle: "codex-local")
        #expect(!summary.hasWrittenGroupRole)
        #expect(summary.groupRole.count == 1)
        #expect(summary.groupRole[0].contains("@codex-local"))
        let anonymous = AgentProfileSummary(defaults: codexDefaults)
        #expect(anonymous.groupRole[0].contains("its handle"))
    }

    @Test func listsAreSplitTheWayPeopleWriteThem() {
        #expect(AgentProfile.items("code\nreview, shell;code") == ["code", "review", "shell"])
        #expect(AgentProfile.items("  ").isEmpty)
        #expect(AgentProfile.items(nil).isEmpty)
    }

    @Test func ablankProfileIsStoredAsNoProfileSoTheSettingsShow() {
        #expect(AgentProfile(canDo: "   ", goodAt: "\n", canAccess: nil).normalized == nil)
        let written = AgentProfile(canDo: "code\nreview", goodAt: nil, canAccess: " the Mac ")
        #expect(written.normalized == AgentProfile(canDo: "code, review", goodAt: nil, canAccess: "the Mac"))
    }

    @Test func theAssignmentPromptTextCarriesEveryField() {
        let profile = AgentProfile(canDo: "reviews diffs", goodAt: "Swift concurrency", canAccess: "the repo")
        let summary = AgentProfileSummary(profile: profile, defaults: codexDefaults,
                                          groupRole: "answers code review requests", handle: "codex-local")
        for fragment in ["reviews diffs", "Swift concurrency", "the repo", "answers code review requests"] {
            #expect(summary.promptText.contains(fragment))
        }
        #expect(summary.promptText.contains("can do: "))
        #expect(summary.promptText.contains("can access: "))
        #expect(summary.promptText.contains("role in this group: "))

    }

    @Test func aProfileSurvivesSavingAndOlderAgentsHaveNone() throws {
        let result = "OSWorld: 40% on test setup\nSource: https://example.com/report"
        let profile = try #require(AgentProfile(canDo: "code", goodAt: "debugging", canAccess: "This Mac",
                                                  benchmarks: "  \(result)  ").normalized)
        #expect(profile.benchmarks == result)
        #expect(AgentProfile(benchmarks: result).normalized?.benchmarks == result)
        #expect(AgentProfile(benchmarks: "  ").normalized == nil)
        let data = try JSONEncoder().encode(profile)
        #expect(try JSONDecoder().decode(AgentProfile.self, from: data) == profile)

        let old = try JSONDecoder().decode(AgentProfile.self, from: Data(#"{"canDo":"code"}"#.utf8))
        #expect(old.canDo == "code")
        #expect(old.benchmarks == nil)
    }

    @Test func aGroupRoleOlderGroupsNeverWroteStillLoads() throws {
        let json = #"{"id":"00000000-0000-0000-0000-0000000000A2","name":"codex local","handle":"codex-local"}"#
        let member = try JSONDecoder().decode(TaskChatMember.self, from: Data(json.utf8))
        #expect(member.groupRole == nil)
        #expect(member.handle == "codex-local")
    }

    @Test func savingTheGroupKeepsEachMembersRole() {
        let id = UUID()
        let existing = [TaskChatMember(id: id, name: "codex local", handle: "codex-local",
                                      groupRole: "owns the Mac build")]
        let members = TaskChatRouting.members(for: [(id: id, name: "codex local")], retaining: existing)
        #expect(members.map(\.groupRole) == ["owns the Mac build"])
        #expect(members.map(\.handle) == ["codex-local"])
    }
}

@Suite("Profiles decide who is asked")
struct AgentProfileAssignmentTests {
    private let codex = UUID()
    private let sai = UUID()
    private let zdr = UUID()

    private var roster: [TaskChatResponder.Candidate] {
        [.init(id: codex, name: "codex local", handle: "codex-local",
               capabilities: ["Codex", "This Mac"], profile: AgentProfileSummary(
                profile: .init(canDo: "edits files", goodAt: "code, debugging", canAccess: "This Mac"),
                groupRole: "owns release triage"), isAvailable: true),
         .init(id: sai, name: "product internal win sai", handle: "product-internal-win-sai",
               capabilities: ["Sai", "this Sai computer"], profile: AgentProfileSummary(
                profile: .init(canDo: String(repeating: "uses websites ", count: 50),
                               goodAt: "websites, browsing", canAccess: "a private Sai computer, staging portal",
                               benchmarks: "OSWorld: recorded score on the test configuration"),
                groupRole: "handles browser validation"), isAvailable: false),
         .init(id: zdr, name: "DeepSeek ZDR", handle: "deepseek-zdr",
               capabilities: ["DeepSeek", "This Mac"], profile: AgentProfileSummary(
                profile: .init(canDo: "analysis", goodAt: "reasoning, research",
                               canAccess: "This Mac, cannot reach the staging portal")), isAvailable: true)]
    }

    private func context(_ text: String, previous: UUID? = nil) -> TaskChatResponder.Context {
        .init(text: text, history: [], candidates: roster, previousResponderID: previous, hasAttachments: false)
    }

    @Test func theProfileWordsSteerTheOfflineChoice() {
        #expect(TaskChatResponder.fallback(for: context("Please do some browsing.")) == sai)
        #expect(TaskChatResponder.fallback(for: context("Do the reasoning pass.")) == zdr)
        #expect(TaskChatResponder.fallback(for: context("Debugging needed on this.")) == codex)
        #expect(TaskChatResponder.fallback(for: context("Can you handle release triage?", previous: zdr)) == codex)
        #expect(TaskChatResponder.fallback(for: context("Check the staging portal.", previous: zdr)) == sai)
        #expect(TaskChatResponder.fallback(for: context("Run browser validation.", previous: codex)) == sai)
        #expect(TaskChatResponder.fallback(for: context("Can you help with this?", previous: sai)) == codex)
    }

    @Test func anUnrelatedPreviousResponderCannotBreakATieBetweenProfileMatches() {
        let sharedProfile = AgentProfileSummary(profile: .init(goodAt: "release triage"))
        let sharedCandidates = roster.prefix(2).map {
            TaskChatResponder.Candidate(id: $0.id, name: $0.name, handle: $0.handle, capabilities: [],
                                        profile: sharedProfile, isAvailable: true)
        }
        let request = TaskChatResponder.Context(text: "Do release triage.", history: [],
                                               candidates: sharedCandidates + roster.suffix(1),
                                               previousResponderID: zdr, hasAttachments: false)
        #expect(TaskChatResponder.fallback(for: request) == codex)
    }

    @Test func thePickerIsGivenEveryCandidatesProfile() throws {
        let prompt = TaskChatResponder.prompt(for: context("Fix the login page."))
        let payload = try #require(try JSONSerialization.jsonObject(with: Data(prompt.utf8)) as? [String: Any])
        let candidates = try #require(payload["candidates"] as? [[String: Any]])
        #expect(candidates.count == 3)
        let profiles = candidates.compactMap { $0["profile"] as? [String: String] }
        #expect(profiles.count == 3)
        let browser = try #require(profiles.first { $0["goodAt"] == "websites, browsing" })
        #expect(browser["canDo"]?.count == 200)
        #expect(browser["canAccess"]?.contains("staging portal") == true)
        #expect(browser["groupRole"] == "handles browser validation")
        #expect(browser["benchmarks"] == "OSWorld: recorded score on the test configuration")
        #expect(TaskChatResponder.instructions.contains("profile"))
    }

    @Test func theMembersOwnTurnSaysWhatItsProfileIs() {
        let summary = AgentProfileSummary(profile: nil,
                                          defaults: .init(canDo: ["Codex"], goodAt: ["code"], canAccess: ["This Mac"]),
                                          groupRole: "fixes the Mac app", handle: "codex-local")
        let instructions = TaskChatResponder.replyInstructions(forGroupDescription: "Weekly triage", profile: summary)
        #expect(instructions.contains("Weekly triage"))
        #expect(instructions.contains("your profile in this group"))
        #expect(instructions.contains("fixes the Mac app"))
        #expect(instructions.contains("This Mac"))
        // Without a profile the group instructions are unchanged.
        #expect(TaskChatResponder.replyInstructions(forGroupDescription: nil, profile: nil).isEmpty)
    }
}
