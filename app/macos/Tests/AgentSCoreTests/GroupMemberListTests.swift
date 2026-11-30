import Foundation
import Testing
@testable import AgentSCore

@Suite("Manage members shows every profile")
struct GroupMemberListTests {
    private let zdr = UUID(uuidString: "00000000-0000-0000-0000-0000000000A1")!
    private let codex = UUID(uuidString: "00000000-0000-0000-0000-0000000000A2")!
    private let sai = UUID(uuidString: "00000000-0000-0000-0000-0000000000A3")!
    private let spare = UUID(uuidString: "00000000-0000-0000-0000-0000000000A4")!

    private func profile(_ canDo: [String], _ goodAt: [String], _ canAccess: [String],
                         role: String?, handle: String) -> [String] {
        AgentProfileSummary(profile: nil, defaults: .init(canDo: canDo, goodAt: goodAt, canAccess: canAccess),
                            groupRole: role, handle: handle).lines
    }

    /// The group in the report: three members on the Mac and a cloud computer.
    private func reportedMembers() -> [GroupMemberProfile] {
        [
            GroupMemberProfile(id: zdr, name: "DeepSeek ZDR", handle: "deepseek-zdr",
                               route: "This Mac · DeepSeek · OpenRouter (cloud) · deepseek/deepseek-v4.1-flash-1017",
                               profileLines: profile(["DeepSeek", "runs on This Mac"], ["analysis", "reasoning"],
                                                     ["apps, files and the screen on This Mac",
                                                      "a hosted model, so requests leave the Mac"],
                                                     role: "drafts long answers and reviews proposals",
                                                     handle: "deepseek-zdr"),
                               group: .currentMember),
            GroupMemberProfile(id: codex, name: "codex local", handle: "codex-local",
                               route: "This Mac · Codex · Use Codex account",
                               details: ["Full access",
                                         "Save to apply this member’s Codex access changes in this group."],
                               profileLines: profile(["Codex", "runs on This Mac", "edits files and runs shell commands"],
                                                     ["code", "repositories", "debugging"],
                                                     ["apps, files and the screen on This Mac", "full access to This Mac"],
                                                     role: "owns the macOS build and fixes the app",
                                                     handle: "codex-local"),
                               group: .currentMember),
            GroupMemberProfile(id: sai, name: "product internal win sai", handle: "product-internal-win-sai",
                               route: "Sai computer · https://staging.api.simular.cloud",
                               profileLines: profile(["Sai", "runs on this Sai computer"], ["websites", "browsing"],
                                                     ["a private cloud computer (Sai)"],
                                                     role: "checks the web app on a Windows desktop",
                                                     handle: "product-internal-win-sai"),
                               group: .currentMember),
        ]
    }

    private func spareAgent() -> GroupMemberProfile {
        GroupMemberProfile(id: spare, name: "AGI", handle: "agi",
                           route: "Private Cloud Computer · Sai",
                           profileLines: profile(["Codex", "runs on a Simular Box"], ["code"],
                                                 ["a private cloud computer (Simular Box)"],
                                                 role: nil, handle: "agi"),
                           group: .available)
    }

    @Test func profileLineCarriesHandleAndRoute() {
        #expect(reportedMembers()[1].profileLine == "@codex-local · This Mac · Codex · Use Codex account")
    }

    @Test func profileLineIsNeverBlank() {
        let agent = GroupMemberProfile(id: spare, name: "AGI", route: "  ", group: .available)
        #expect(!agent.profileLine.isEmpty)
        #expect(agent.profileLine == "Route unknown")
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

    @Test func everyRowIsTallEnoughForItsOwnProfile() {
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

    @Test func theWorkspaceLineCountsTowardTheRowHeight() {
        let folder = URL(fileURLWithPath: "/Users/ang/work/agent-s")
        let without = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac", group: .currentMember)
        let with = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac",
                                      workspace: folder, group: .currentMember)
        #expect(GroupMemberSheetLayout.rowHeight(with) - GroupMemberSheetLayout.rowHeight(without)
                == GroupMemberSheetLayout.detailLineHeight)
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

    // MARK: - The profile the user asked for

    @Test func everyMemberRowCarriesItsWholeProfile() {
        for member in reportedMembers() {
            let lines = member.profileLines
            #expect(lines.count == 4)
            #expect(lines[0].hasPrefix("Can do: "))
            #expect(lines[1].hasPrefix("Good at: "))
            #expect(lines[2].hasPrefix("Can access: "))
            #expect(lines[3].hasPrefix("In this group: "))
            #expect(lines.allSatisfy { $0.count > $0.prefix(while: { $0 != ":" }).count + 2 })
        }
        #expect(reportedMembers()[1].profileLines[3].contains("owns the macOS build"))
    }

    @Test func theProfileLinesCountTowardTheRowHeight() {
        let plain = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac", group: .currentMember)
        let profiled = GroupMemberProfile(id: codex, name: "codex local", route: "This Mac",
                                          profileLines: reportedMembers()[1].profileLines, group: .currentMember)
        let expected = reportedMembers()[1].profileLines.reduce(0) { $0 + GroupMemberSheetLayout.lineHeight($1) }
        #expect(GroupMemberSheetLayout.rowHeight(profiled) - GroupMemberSheetLayout.rowHeight(plain) == expected)
    }

    /// The reported bug behind "I can't see the profile": the row is wider than before, and a line too
    /// long for it wraps and adds height instead of being elided.
    @Test func aLongProfileLineWrapsInsteadOfEliding() {
        let model = "deepseek/deepseek-v4.1-flash-1017"
        #expect(model.count < GroupMemberSheetLayout.charactersPerLine)
        #expect(GroupMemberSheetLayout.width >= 560)

        let long = "Can do: " + String(repeating: "runs shell commands and reviews diffs in the workspace, ", count: 8)
        #expect(GroupMemberSheetLayout.wrappedLineCount(long) >= 4)
        #expect(GroupMemberSheetLayout.lineHeight(long)
                > GroupMemberSheetLayout.detailLineHeight * Double(GroupMemberSheetLayout.wrappedLineCount(long)) * 0.99)

        let tall = GroupMemberProfile(id: zdr, name: "DeepSeek ZDR", route: "This Mac",
                                      profileLines: [long], group: .currentMember)
        #expect(GroupMemberSheetLayout.rowHeight(tall)
                >= GroupMemberSheetLayout.rowHeight(GroupMemberProfile(id: zdr, name: "DeepSeek ZDR",
                                                                       route: "This Mac", group: .currentMember))
                    + 4 * GroupMemberSheetLayout.detailLineHeight)
    }

    @Test func theSheetIsTallEnoughForFourProfileLinesPerMember() {
        let sections = GroupMemberSections(currentMembers: reportedMembers(), available: [spareAgent()])
        let height = GroupMemberSheetLayout.sheetHeight(for: sections)
        let rows = sections.currentMembers.reduce(0) { $0 + GroupMemberSheetLayout.rowHeight($1) }
        #expect(rows > GroupMemberSheetLayout.sectionHeaderHeight + GroupMemberSheetLayout.sectionSpacing)
        // The members come first and every one of their rows fits above the fold: their profiles are
        // what the user opens this sheet to read.
        #expect(height > rows)
        #expect(height == min(GroupMemberSheetLayout.requiredHeight(for: sections),
                              GroupMemberSheetLayout.maximumHeight))
        // A group this detailed scrolls rather than being clipped silently, and the clamp never hides
        // the members: their rows alone are inside the visible height.
        #expect(sections.currentMembers.reduce(0) { $0 + GroupMemberSheetLayout.rowHeight($1) }
                < height - GroupMemberSheetLayout.footerHeight - GroupMemberSheetLayout.headerHeight)
    }

    @Test func aProfileOnlyGroupStillFitsWithoutScrolling() {
        // Three members with profiles and no spare agents is the reported group before it grew.
        let sections = GroupMemberSections(currentMembers: reportedMembers(), available: [])
        #expect(GroupMemberSheetLayout.requiredHeight(for: sections)
                < GroupMemberSheetLayout.maximumHeight)
        #expect(GroupMemberSheetLayout.sheetHeight(for: sections)
                == GroupMemberSheetLayout.requiredHeight(for: sections))
    }
}
