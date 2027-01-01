import Foundation

/// A member that stops for a reason the request did not cause should not end the round. The group
/// hands the same request to another member whose profile fits, the way a person would ask someone
/// else on the team after a tool they were using fell over.
public enum TaskChatRecovery {
    /// Failures the user has to clear first. Another member would stop the same way, or the work may
    /// already be done and a second run would repeat it.
    private static let needsTheUser = [
        "send the task again",
        "send the files again",
        "check the result before sending again",
        "model route changed",
        "connection changed",
    ]

    /// Whether another member can still take the request. The assignment cannot know about a
    /// timeout, a crash, or a computer that went away, so those go to someone else.
    public static func canHandOver(after failure: String, needsOpenRouterKey: Bool = false) -> Bool {
        if needsOpenRouterKey { return false }
        let text = failure.lowercased()
        return !needsTheUser.contains { text.contains($0) }
    }

    /// Who takes over. A member on another harness or computer comes first, because the same setup
    /// usually stops the same way. Nil means nobody is left to ask.
    public static func handover(for context: TaskChatResponder.Context,
                                avoiding setup: String?, requiringAvailable: Bool = false) -> TaskChatResponder.Decision? {
        let eligible = requiringAvailable ? context.candidates.filter(\.isAvailable) : context.candidates
        let elsewhere = setup == nil ? [] : eligible.filter { $0.setup != setup }
        let candidates = elsewhere.isEmpty ? eligible : elsewhere
        guard !candidates.isEmpty else { return nil }
        let narrowed = TaskChatResponder.Context(
            text: context.text, history: context.history, candidates: candidates,
            // The member that stopped is not the one to follow up with.
            previousResponderID: nil, hasAttachments: context.hasAttachments,
            groupDescription: context.groupDescription, assignmentMemory: context.assignmentMemory)
        // The request did not change, so taking over teaches nothing new about who it belongs to.
        return TaskChatResponder.fallbackDecision(for: narrowed)
    }
}
