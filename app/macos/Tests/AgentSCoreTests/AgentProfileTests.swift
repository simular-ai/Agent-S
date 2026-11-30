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
        #expect(summary.lines.count == 4)
        #expect(summary.lines.allSatisfy { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
        #expect(summary.lines[0].hasPrefix("Can do: "))
        #expect(summary.lines[1].hasPrefix("Good at: "))
        #expect(summary.lines[2].hasPrefix("Can access: "))
        #expect(summary.lines[3].hasPrefix("In this group: "))
        #expect(summary.lines[0].contains("Codex"))
    }

    @Test func nothingAtAllStillNeverRendersABlankLine() {
        let summary = AgentProfileSummary(profile: nil, defaults: .init())
        #expect(summary.lines.count == 4)
        #expect(summary.lines.allSatisfy { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
        #expect(!summary.promptText.isEmpty)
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
        // The offline picker matches a request against the same words the profile shows.
        #expect(summary.capabilityWords.contains("Swift concurrency"))
        #expect(summary.capabilityWords.contains("reviews diffs"))
    }

    @Test func aProfileSurvivesSavingAndOlderAgentsHaveNone() throws {
        let profile = AgentProfile(canDo: "code", goodAt: "debugging", canAccess: "This Mac")
        let data = try JSONEncoder().encode(profile)
        #expect(try JSONDecoder().decode(AgentProfile.self, from: data) == profile)

        // An agent saved before profiles existed still loads: the field is simply absent.
        struct Old: Codable { var name: String; var profile: AgentProfile? }
        let old = try JSONDecoder().decode(Old.self, from: Data(#"{"name":"codex local"}"#.utf8))
        #expect(old.profile == nil)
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
               capabilities: ["Codex", "This Mac"], profile: "can do: edits files; can access: This Mac",
               searchTerms: ["code", "repositories", "debugging"], isAvailable: true),
         .init(id: sai, name: "product internal win sai", handle: "product-internal-win-sai",
               capabilities: ["Sai", "this Sai computer"], profile: "can do: uses websites; can access: a private Sai computer",
               searchTerms: ["websites", "browsing"], isAvailable: true),
         .init(id: zdr, name: "DeepSeek ZDR", handle: "deepseek-zdr",
               capabilities: ["DeepSeek", "This Mac"], profile: "can do: analysis; can access: This Mac",
               searchTerms: ["analysis", "reasoning", "research"], isAvailable: true)]
    }

    private func context(_ text: String, previous: UUID? = nil) -> TaskChatResponder.Context {
        .init(text: text, history: [], candidates: roster, previousResponderID: previous, hasAttachments: false)
    }

    @Test func theProfileWordsSteerTheOfflineChoice() {
        // "browsing" is only in sai's profile, not in the harness capabilities alone.
        #expect(TaskChatResponder.fallback(for: context("Please do some browsing.")) == sai)
        #expect(TaskChatResponder.fallback(for: context("Do the reasoning pass.")) == zdr)
        #expect(TaskChatResponder.fallback(for: context("Debugging needed on this.")) == codex)
    }

    @Test func thePickerIsGivenEveryCandidatesProfile() throws {
        let prompt = TaskChatResponder.prompt(for: context("Fix the login page."))
        let payload = try #require(try JSONSerialization.jsonObject(with: Data(prompt.utf8)) as? [String: Any])
        let candidates = try #require(payload["candidates"] as? [[String: Any]])
        #expect(candidates.count == 3)
        let profiles = candidates.compactMap { $0["profile"] as? String }
        #expect(profiles.count == 3)
        #expect(profiles.contains { $0.contains("edits files") })
        #expect(profiles.contains { $0.contains("private Sai computer") })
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
