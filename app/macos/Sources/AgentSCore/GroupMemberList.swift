import Foundation

/// One row of a group chat's **Manage members** dialog: the checkbox, the avatar, and underneath it
/// the agent's profile line. The dialog used to build that line inline and size itself with a fixed
/// height, so a group with a few detailed members pushed the available agents below the footer and
/// the profile "disappeared". The rows and the height are computed here, where they can be tested.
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
    /// The agent's own profile, one labelled line each: what it can do, what it is good at, what it
    /// can access, and its job in this group. Drawn under the route, and never empty.
    public let profileLines: [String]
    public let group: Group

    public init(id: UUID, name: String, handle: String? = nil, route: String,
                workspace: URL? = nil, details: [String] = [], profileLines: [String] = [], group: Group) {
        self.id = id
        self.name = name
        self.handle = handle
        self.route = route
        self.workspace = workspace
        self.details = details
        self.profileLines = profileLines
        self.group = group
    }

    /// The line under the agent's name. Never empty: an agent whose route is unknown still says so,
    /// rather than drawing a row with no profile at all.
    public var profileLine: String {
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
    /// Wide enough to read a profile line without eliding the model or the folder. The dialog asks
    /// for this width and grows in height to fit its rows.
    public static let width: Double = 560
    public static let minimumHeight: Double = 460
    public static let maximumHeight: Double = 900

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
    /// What a row's text loses to the form insets, the checkbox and the avatar.
    static let textInset: Double = 116
    /// Caption text averages about six points a character at this width; assume less, so a wrapped
    /// profile line adds a whole line instead of being clipped.
    static let pointsPerCharacter: Double = 5.2

    /// The width a row's text gets after the checkbox, the avatar and the row padding.
    public static var textWidth: Double { width - textInset }

    /// How many characters of caption text fit on one line of a row.
    public static var charactersPerLine: Int { max(20, Int(textWidth / pointsPerCharacter)) }

    /// How many lines a row text occupies once it wraps, split on the newlines it already has.
    public static func wrappedLineCount(_ text: String) -> Int {
        text.split(separator: "\n", omittingEmptySubsequences: false).reduce(0) { count, paragraph in
            count + max(1, Int((Double(paragraph.count) / Double(charactersPerLine)).rounded(.up)))
        }
    }

    /// The height one row text needs, wrapped lines included.
    public static func lineHeight(_ text: String) -> Double {
        detailLineHeight * Double(wrappedLineCount(text))
    }

    /// Height of one row: name, route, the agent's profile lines (wrapped), and a line for the
    /// workspace and each detail.
    public static func rowHeight(_ profile: GroupMemberProfile) -> Double {
        let detailLines = profile.details.count + (profile.workspace == nil ? 0 : 1)
        return rowPadding + nameLineHeight + detailLineHeight
            + profile.profileLines.reduce(0) { $0 + lineHeight($1) }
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
