import Foundation
import Testing
@testable import AgentSCore

@Suite("Manage members sizes compact rows")
struct GroupMemberListTests {
    private let zdr = UUID(uuidString: "00000000-0000-0000-0000-0000000000A1")!
    private let codex = UUID(uuidString: "00000000-0000-0000-0000-0000000000A2")!
    private let sai = UUID(uuidString: "00000000-0000-0000-0000-0000000000A3")!
    private let spare = UUID(uuidString: "00000000-0000-0000-0000-0000000000A4")!

    /// The group in the report: three members on the Mac and a cloud computer.
    private func reportedMembers() -> [GroupMemberProfile] {
        [
            GroupMemberProfile(id: zdr, name: "DeepSeek ZDR", handle: "deepseek-zdr",
                               route: "This Mac · DeepSeek · OpenRouter (cloud) · deepseek/deepseek-v4.1-flash-1017",
                               group: .currentMember),
            GroupMemberProfile(id: codex, name: "codex local", handle: "codex-local",
                               route: "This Mac · Codex · Use Codex account",
                               details: ["Full access",
                                         "Save to apply this member’s Codex access changes in this group."],
                               group: .currentMember),
            GroupMemberProfile(id: sai, name: "product internal win sai", handle: "product-internal-win-sai",
                               route: "Sai computer · https://staging.api.simular.cloud",
                               group: .currentMember),
        ]
    }

    private func spareAgent() -> GroupMemberProfile {
        GroupMemberProfile(id: spare, name: "AGI", handle: "agi",
                           route: "Private Cloud Computer · Sai",
                           group: .available)
    }

    @Test func routeLineCarriesHandleAndRoute() {
        #expect(reportedMembers()[1].routeLine == "@codex-local · This Mac · Codex · Use Codex account")
    }

    @Test func routeLineIsNeverBlank() {
        let agent = GroupMemberProfile(id: spare, name: "AGI", route: "  ", group: .available)
        #expect(!agent.routeLine.isEmpty)
        #expect(agent.routeLine == "Route unknown")
    }

    @Test func availableAgentsExcludeCurrentMembers() {
        // The live agent list also contains the members; they must not be offered twice.
        let sections = GroupMemberSections(currentMembers: reportedMembers(),
                                           available: [reportedMembers()[1], spareAgent()])
        #expect(sections.currentMembers.map(\.id) == [zdr, codex, sai])
        #expect(sections.availableAgents.map(\.id) == [spare])
    }

    /// Regression: the profile of an agent that has not joined yet disappears below the footer,
    /// because a fixed 500-point sheet had no room for the members' detail lines.
    @Test func aFixedSheetHeightWasTooShortForTheReportedGroup() {
        let sections = GroupMemberSections(currentMembers: reportedMembers(), available: [spareAgent()])
        #expect(GroupMemberSheetLayout.requiredHeight(for: sections) > 500)
    }

    @Test func theSheetGrowsToShowTheFirstAvailableAgent() {
        let withCandidate = GroupMemberSections(currentMembers: reportedMembers(), available: [spareAgent()])
        let membersOnly = GroupMemberSections(currentMembers: reportedMembers(), available: [])

        // The sheet asks for the room the candidate's section needs, and clamps only past the maximum,
        // where the form scrolls instead.
        #expect(GroupMemberSheetLayout.requiredHeight(for: withCandidate)
                - GroupMemberSheetLayout.requiredHeight(for: membersOnly)
                > GroupMemberSheetLayout.rowHeight(spareAgent()))
        #expect(GroupMemberSheetLayout.sheetHeight(for: withCandidate)
                == min(GroupMemberSheetLayout.requiredHeight(for: withCandidate),
                       GroupMemberSheetLayout.maximumHeight))
    }

    @Test func everyRowIsTallEnoughForItsRouteAndDetails() {
        for profile in reportedMembers() + [spareAgent()] {
            let row = GroupMemberSheetLayout.rowHeight(profile)
            #expect(row > GroupMemberSheetLayout.nameLineHeight + GroupMemberSheetLayout.detailLineHeight
                    * Double(profile.details.count))
        }
    }

    @Test func aLongMemberListClampsAndScrolls() {
        let many = (0..<40).map { index in
            GroupMemberProfile(id: UUID(), name: "agent \(index)", route: "This Mac · Codex", group: .currentMember)
        }
        let sections = GroupMemberSections(currentMembers: many, available: [spareAgent()])
        #expect(GroupMemberSheetLayout.sheetHeight(for: sections) == GroupMemberSheetLayout.maximumHeight)
    }

    @Test func anEmptyGroupStillGetsAUsableSheet() {
        let sections = GroupMemberSections(currentMembers: [], available: [])
        #expect(GroupMemberSheetLayout.sheetHeight(for: sections) == GroupMemberSheetLayout.minimumHeight)
    }

    @Test func theRowStaysOneLineAndTheWorkspaceMovesToTheProfile() {
        let folder = URL(fileURLWithPath: "/Users/ang/work/agent-s")
        let plain = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac", group: .currentMember)
        // The workspace and the setup's health share the member's row instead of adding lines to it.
        let with = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac",
                                      workspace: folder, group: .currentMember)
        #expect(GroupMemberSheetLayout.rowHeight(with) == GroupMemberSheetLayout.rowHeight(plain))
        let health = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac", group: .currentMember,
                                        health: TaskChatHealth.Status(completed: 3, failed: 1))
        #expect(GroupMemberSheetLayout.rowHeight(health) == GroupMemberSheetLayout.rowHeight(plain))
    }

    @Test func detailLinesAddHeight() {
        let plain = GroupMemberProfile(id: zdr, name: "DeepSeek ZDR", route: "This Mac", group: .currentMember)
        let detailed = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac",
                                          details: ["Full access", "Save to apply changes."],
                                          group: .currentMember)
        #expect(GroupMemberSheetLayout.rowHeight(detailed) > GroupMemberSheetLayout.rowHeight(plain))
        #expect(GroupMemberSheetLayout.rowHeight(detailed) - GroupMemberSheetLayout.rowHeight(plain)
                == 2 * GroupMemberSheetLayout.detailLineHeight)
    }

    /// Regression: a 900-point maximum could never fit the chat window (minimum content height
    /// 560), so the sheet ran off the bottom edge. The cap must stay under that minimum, and a
    /// group this size must then scroll rather than grow.
    @Test func theReportedGroupStaysShorterThanTheWindowAndScrolls() {
        let sections = GroupMemberSections(currentMembers: reportedMembers(), available: [spareAgent()])
        let height = GroupMemberSheetLayout.sheetHeight(for: sections)
        #expect(height == GroupMemberSheetLayout.maximumHeight)
        #expect(height < 560)
        #expect(GroupMemberSheetLayout.requiredHeight(for: sections) > height)
    }
}
