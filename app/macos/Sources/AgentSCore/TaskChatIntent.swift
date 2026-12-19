import Foundation

extension TaskChatResponder {
    public struct Interpretation: Decodable, Sendable {
        public enum Intent: String, Decodable, Sendable {
            case new, `continue`, fresh, clarify
        }

        public let intent: Intent
        public let relatedMessageID: UUID?
        public let contributorMessageIDs: [UUID]
        public let suitableMemberIDs: [UUID]
        public let bestFitMemberIDs: [UUID]?
        public let matchedAssignmentRuleID: UUID?
        public let newAssignmentCondition: String?
    }

    public enum RoutingOutcome: Sendable {
        case assign(Decision, eligibleMemberIDs: Set<UUID>?, contributors: Set<UUID>)
        case clarify
        case noIndependentMember
        case noEligibleMember
    }

    public static func interpretation(from response: String, in context: Context) -> Interpretation? {
        let text = response.trimmingCharacters(in: .whitespacesAndNewlines)
        let opening = "```json\n"
        let closing = "\n```"
        let json = text.hasPrefix(opening) && text.hasSuffix(closing)
            ? String(text.dropFirst(opening.count).dropLast(closing.count)) : text
        guard let result = try? JSONDecoder().decode(Interpretation.self, from: Data(json.utf8)),
              Set(result.suitableMemberIDs).isSubset(of: Set(modelCandidates(in: context).map(\.id))),
              Set(result.bestFitMemberIDs ?? []).isSubset(of: Set(result.suitableMemberIDs)) else { return nil }
        let evidence = modelHistory(in: context) + context.artifactReplies.suffix(6)
            + [context.quotedMessage].compactMap { $0 }
        guard result.relatedMessageID.map({ id in evidence.contains { $0.id == id } }) ?? true,
              Set(result.contributorMessageIDs).isSubset(of: Set(evidence.filter { $0.agentAuthorID != nil }.map(\.id)))
        else { return nil }
        return result
    }

    public static func route(_ context: Context, interpretation proposed: Interpretation? = nil) -> RoutingOutcome {
        let explicitFreshPass = requestsFreshPass(context.text, quote: context.quotedMessage)
        // A mistaken fresh pass can filter out the member who could answer the lookup.
        let interpretation = proposed?.intent == .fresh && !explicitFreshPass && isStandaloneLookup(context)
            ? nil : proposed
        if interpretation?.intent == .clarify { return .clarify }
        let independent = interpretation?.intent == .fresh || explicitFreshPass
        let linkedUpdate = interpretation == nil && !context.artifactReplies.isEmpty
            && context.text.range(of: #"(?i)^\s*(?:please\s+)?(?:fix|address|update|revise|rebase)\b"#,
                                  options: .regularExpression) != nil
        let continuing = !independent && (interpretation?.intent == .continue || linkedUpdate
            || TaskChatRouting.isContinuationRequest(context.text))
        let evidence = context.history + context.artifactReplies + [context.quotedMessage].compactMap { $0 }
        let related = interpretation?.relatedMessageID.flatMap { id in evidence.first { $0.id == id } }
        let priorOwner = related.flatMap { owner(of: $0, in: evidence) }
            ?? context.quotedMessage.flatMap { owner(of: $0, in: evidence) }
            ?? (linkedUpdate ? context.artifactReplies.last { reportsChange($0.text) }?.agentAuthorID : nil)
        let excluded = independent ? contributors(in: context, interpretation: interpretation) : []
        if independent, pullRequests(in: context.text).isEmpty, related == nil {
            let links = artifactLinks(in: context.text, reference: context.quotedMessage, history: context.history)
            if links.count > 1 || (excluded.isEmpty && context.quotedMessage == nil) { return .clarify }
        }
        var suitable = interpretation.map { Set($0.suitableMemberIDs) }
        // For a requested independent review, keep the contributor exclusions even
        // when the model overlooked every remaining reviewer.
        if explicitFreshPass, let ids = suitable,
           !context.candidates.contains(where: { !excluded.contains($0.id) && ids.contains($0.id) }) {
            suitable = nil
        }
        let candidates = context.candidates.filter {
            !excluded.contains($0.id) && (suitable?.contains($0.id) ?? true)
        }
        let eligible = Set(candidates.map(\.id))
        // Model preferences can eliminate the entire roster. Retry with the user's
        // words and the same authorized candidates before giving up.
        if eligible.isEmpty, interpretation != nil, !explicitFreshPass {
            return route(context)
        }
        guard !eligible.isEmpty else { return independent ? .noIndependentMember : .noEligibleMember }

        let continuationOwner = priorOwner ?? (linkedUpdate ? nil : context.previousResponderID)
        if continuing, let id = continuationOwner, eligible.contains(id) {
            return .assign(.init(responderID: id), eligibleMemberIDs: suitable, contributors: [])
        }

        if !independent, !continuing, let ruleID = interpretation?.matchedAssignmentRuleID,
           let rule = conditionalRules(for: context).first(where: { $0.id == ruleID }),
           eligible.contains(rule.preferredResponderID) {
            return .assign(.init(responderID: rule.preferredResponderID),
                           eligibleMemberIDs: suitable, contributors: excluded)
        }

        let rankingText = interpretation == nil && independent
            && !artifactLinks(in: context.text, reference: context.quotedMessage, history: context.history).isEmpty
            ? context.text + " code repository" : context.text
        let bestFit = Set(interpretation?.bestFitMemberIDs ?? [])
        let preferred = candidates.filter { bestFit.contains($0.id) }
        let ranked = Context(text: rankingText, history: context.history,
                             candidates: preferred.isEmpty ? candidates : preferred,
                             previousResponderID: nil, hasAttachments: context.hasAttachments,
                             groupDescription: context.groupDescription,
                             assignmentMemory: independent || continuing ? [] : context.assignmentMemory)
        let canLearn = !independent && !continuing && context.candidates.count > 1
        guard let choice = fallbackDecision(for: ranked, canProposeCondition: canLearn && interpretation == nil)
        else { return .noEligibleMember }
        let condition: AssignmentCondition?
        if canLearn, candidates.count == 1 || preferred.count == 1,
           let proposed = interpretation?.newAssignmentCondition {
            condition = AssignmentCondition(text: proposed.trimmingCharacters(in: .whitespacesAndNewlines))
        } else {
            condition = choice.assignmentCondition
        }
        return .assign(.init(responderID: choice.responderID, assignmentCondition: condition),
                       eligibleMemberIDs: suitable, contributors: excluded)
    }

    /// Agent replies use the member ID even when the visible author name is a clone.
    public static func contributors(in context: Context, interpretation: Interpretation? = nil) -> Set<UUID> {
        let evidence = context.history + context.artifactReplies + [context.quotedMessage].compactMap { $0 }
        let referenced = Set(interpretation?.contributorMessageIDs ?? [])
        var contributors = Set(evidence.filter { referenced.contains($0.id) }.compactMap(\.agentAuthorID))
        let related = interpretation?.relatedMessageID.flatMap { id in evidence.first { $0.id == id } }
            ?? context.quotedMessage
        let directLinks = pullRequests(in: context.text)
        let links = artifactLinks(in: context.text, reference: related, history: context.history)
        for reply in evidence where !links.isDisjoint(with: pullRequests(in: reply.text)) && reportsChange(reply.text) {
            if let id = reply.agentAuthorID { contributors.insert(id) }
        }
        if directLinks.isEmpty, contributors.isEmpty {
            if let related, let member = owner(of: related, in: evidence) {
                contributors.insert(member)
            } else if related == nil, links.isEmpty, let previous = context.previousResponderID {
                contributors.insert(previous)
            }
        }
        return contributors
    }

    private static func isStandaloneLookup(_ context: Context) -> Bool {
        guard context.quotedMessage == nil, !context.hasAttachments, pullRequests(in: context.text).isEmpty else {
            return false
        }
        let pattern = #"""
        (?ix) ^ \s*
        (?: what(?:['’]s|\s+is) | where\s+(?:is|can\s+i\s+find) | (?:please\s+)?(?:find|look\s+up) )
        \s+ [^?\r\n]* \b(?:urls?|endpoints?|hostnames?|links?|ports?|addresses?)\b [^?\r\n]* \?? \s* $
        """#
        return context.text.range(of: pattern, options: .regularExpression) != nil
    }

    public static func requestsFreshPass(_ text: String, quote: TaskChatMessage? = nil) -> Bool {
        if text.range(of: #"(?i)^\s*(?:please\s+)?(?:add|build|create|implement|design|document)\b"#,
                      options: .regularExpression) != nil { return false }
        if text.range(of: #"(?i)\b(?:second opinion|fresh (?:look|pass|review|eyes)|independent (?:review|assessment|check)|independently review)\b|\b(?:have|ask|let|use) (?:a )?(?:another|different) (?:agent|reviewer)\b|\b(?:another|different) (?:agent|reviewer) (?:review|check|assess|verify)\b"#,
                      options: .regularExpression) != nil { return true }
        return text.range(of: #"(?im)(?:^|[.!?]\s+)\s*(?:@[\w-]+[:,]?\s+)*(?:(?:please|(?:can|could|would|will) you)\s+)*(?:review|critique|re-review)\b"#,
                          options: .regularExpression) != nil
            && (text.range(of: #"(?i)\b(?:PR|pull request)\b"#, options: .regularExpression) != nil
                || !pullRequests(in: text).isEmpty || !pullRequests(in: quote?.text ?? "").isEmpty)
    }

    public static func repliesAboutArtifacts(in text: String, quote: TaskChatMessage?,
                                             history: [TaskChatMessage]) -> [TaskChatMessage] {
        let links = artifactLinks(in: text, reference: quote, history: history)
        guard !links.isEmpty else { return [] }
        return history.filter { $0.agentAuthorID != nil && !links.isDisjoint(with: pullRequests(in: $0.text)) }
    }

    private static func artifactLinks(in text: String, reference: TaskChatMessage?,
                                      history: [TaskChatMessage]) -> Set<String> {
        let direct = pullRequests(in: text)
        if !direct.isEmpty { return direct }
        if let reference { return pullRequests(in: reference.text) }
        if text.range(of: #"(?i)\b(?:this|that|the) (?:pr|pull request)\b"#,
                      options: .regularExpression) != nil {
            return history.reversed().prefix(6).lazy.map { pullRequests(in: $0.text) }
                .first { !$0.isEmpty } ?? []
        }
        return []
    }

    private static func owner(of message: TaskChatMessage, in evidence: [TaskChatMessage]) -> UUID? {
        message.agentAuthorID ?? evidence.reversed().first {
            $0.agentAuthorID != nil && ($0.requestMessageID ?? $0.originalUserMessageID) == message.id
        }?.agentAuthorID
    }

    private static let pullRequestURL = try! NSRegularExpression(
        pattern: #"(?i)https://github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+/pull/[0-9]+\b"#)

    private static func pullRequests(in text: String) -> Set<String> {
        Set(pullRequestURL.matches(in: text, range: NSRange(text.startIndex..., in: text)).compactMap {
            Range($0.range, in: text).map { text[$0].lowercased() }
        })
    }

    private static func reportsChange(_ text: String) -> Bool {
        text.range(of: #"(?im)^\s*(?:[-*]\s+)?(?:\*\*)?(?:I\s+(?:also\s+)?)?(?:opened|created|drafted|implemented|fixed|updated|pushed|rebased|merged|addressed|added|changed)\b"#,
                   options: .regularExpression) != nil
    }
}
