import Foundation

/// The compact row shown in **Manage members** and the mention picker.
public struct GroupMemberProfile: Identifiable, Equatable, Sendable {
    public enum Group: Sendable { case currentMember, available }
    public let id: UUID
    public let name: String
    public let handle: String?
    /// The agent's memory route, e.g. "This Mac · Codex · Use Codex account".
    public let route: String
    /// Folder the agent works in, drawn under the profile.
    public let workspace: URL?
    /// Extra lines the dialog draws under the profile: Codex access mode, notes.
    public let details: [String]
    public let group: Group
    /// How this member's setup has been doing in this group. Nil when there is nothing to read.
    public let health: TaskChatHealth.Status?

    public init(id: UUID, name: String, handle: String? = nil, route: String,
                workspace: URL? = nil, details: [String] = [], group: Group,
                health: TaskChatHealth.Status? = nil) {
        self.id = id
        self.name = name
        self.handle = handle
        self.route = route
        self.workspace = workspace
        self.details = details
        self.group = group
        self.health = health
    }

    /// The handle and route shown under the agent's name.
    public var routeLine: String {
        let route = route.trimmingCharacters(in: .whitespacesAndNewlines)
        let shown = route.isEmpty ? "Route unknown" : route
        guard let handle, !handle.isEmpty else { return shown }
        return "@\(handle) · \(shown)"
    }
}

/// The two lists the dialog draws, in display order: current members first, then the agents that
/// can still be added. An agent that is already a member never appears twice.
public struct GroupMemberSections: Equatable, Sendable {
    public let currentMembers: [GroupMemberProfile]
    public let availableAgents: [GroupMemberProfile]

    public init(currentMembers: [GroupMemberProfile], available: [GroupMemberProfile]) {
        self.currentMembers = currentMembers
        let memberIDs = Set(currentMembers.map(\.id))
        var seen = memberIDs
        self.availableAgents = available.filter { seen.insert($0.id).inserted }
    }
}

/// The dialog's size. Every row is at least a name line, a profile line and its details, so the sheet
/// asks for the height those rows need instead of a fixed 500 points that clipped them.
public enum GroupMemberSheetLayout {
    /// Room for the compact row, its route, and the Profile button.
    public static let width: Double = 560
    public static let minimumHeight: Double = 460
    /// Capped below the chat window's 560-point minimum (AgentSApp.swift:16) so the sheet fits
    /// at any window size; a longer member list scrolls inside the form instead.
    public static let maximumHeight: Double = 520

    static let headerHeight: Double = 52
    static let footerHeight: Double = 52
    static let sectionHeaderHeight: Double = 30
    static let sectionSpacing: Double = 12
    static let rowPadding: Double = 10
    static let nameLineHeight: Double = 20
    static let detailLineHeight: Double = 17
    static let titleFieldHeight: Double = 26
    static let descriptionFieldHeight: Double = 64
    static let captionHeight: Double = 44
    static let errorHeight: Double = 20
    /// Rows and section spacing in a grouped form are wider than their text; err generous so the
    /// sheet never ends up a few points short of its last row.
    static let slack: Double = 24
    /// Height of the compact row. The profile opens in a separate popover.
    public static func rowHeight(_ profile: GroupMemberProfile) -> Double {
        // One row per member: the name and its health share a line, so only the warnings add one.
        let detailLines = profile.details.count
        return rowPadding + nameLineHeight + detailLineHeight
            + detailLineHeight * Double(detailLines)
    }

    /// What the dialog needs to show every row without scrolling, including the footer.
    public static func requiredHeight(for sections: GroupMemberSections,
                                      showsGroupDetails: Bool = true,
                                      hasError: Bool = false) -> Double {
        var height = headerHeight + footerHeight + slack
        if !sections.currentMembers.isEmpty {
            height += sectionHeaderHeight + sectionSpacing
            height += sections.currentMembers.reduce(0) { $0 + rowHeight($1) }
        }
        if !sections.availableAgents.isEmpty {
            height += sectionHeaderHeight + sectionSpacing
            height += sections.availableAgents.reduce(0) { $0 + rowHeight($1) }
        }
        if showsGroupDetails {
            height += sectionSpacing + titleFieldHeight + descriptionFieldHeight + captionHeight
        }
        height += captionHeight
        if hasError { height += errorHeight }
        return height
    }

    /// The height to give the sheet: enough for the rows, clamped so a long member list scrolls
    /// rather than running off the screen.
    public static func sheetHeight(for sections: GroupMemberSections,
                                   showsGroupDetails: Bool = true,
                                   hasError: Bool = false) -> Double {
        let needed = requiredHeight(for: sections, showsGroupDetails: showsGroupDetails, hasError: hasError)
        return min(max(needed, minimumHeight), maximumHeight)
    }
}
