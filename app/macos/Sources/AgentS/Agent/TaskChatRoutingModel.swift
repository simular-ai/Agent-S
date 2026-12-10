import AgentSCore
import Foundation
#if canImport(FoundationModels)
import FoundationModels

@available(macOS 26.0, *)
@Generable
private struct TaskChatRoutingResponse {
    @Guide(description: "Use new for a self-contained task.", .anyOf(["new", "continue", "fresh", "clarify"]))
    var intent: String
    var relatedMessageID: String?
    var contributorMessageIDs: [String]
    var suitableMemberIDs: [String]
    var bestFitMemberIDs: [String]
    var matchedAssignmentRuleID: String?
    var newAssignmentCondition: String?

    func interpretation(in context: TaskChatResponder.Context) -> TaskChatResponder.Interpretation? {
        let hasPriorWork = context.previousResponderID != nil || context.quotedMessage != nil
            || !context.artifactReplies.isEmpty || context.history.contains { $0.agentAuthorID != nil }
        let resolvedIntent = intent == "continue" && !hasPriorWork ? "new" : intent
        let independent = resolvedIntent == "fresh"
            || TaskChatResponder.requestsFreshPass(context.text, quote: context.quotedMessage)
        let identifiers = TaskChatResponder.ModelIdentifiers(in: context)
        let suitable = suitableMemberIDs.compactMap(identifiers.memberID)
        guard suitable.count == suitableMemberIDs.count else { return nil }
        var fields: [String: Any] = [
            "intent": resolvedIntent,
            "contributorMessageIDs": hasPriorWork && independent ? contributorMessageIDs : [],
            "suitableMemberIDs": suitable.map(\.uuidString),
            "bestFitMemberIDs": bestFitMemberIDs.compactMap(identifiers.memberID).map(\.uuidString),
        ]
        if hasPriorWork, independent || resolvedIntent == "continue" {
            fields["relatedMessageID"] = UUID(uuidString: relatedMessageID ?? "")?.uuidString
        }
        fields["matchedAssignmentRuleID"] = matchedAssignmentRuleID.flatMap(identifiers.ruleID)?.uuidString
        fields["newAssignmentCondition"] = present(newAssignmentCondition)
        guard let data = try? JSONSerialization.data(withJSONObject: fields) else { return nil }
        return TaskChatResponder.interpretation(from: String(decoding: data, as: UTF8.self), in: context)
    }

    private func present(_ value: String?) -> String? {
        guard let value, !value.isEmpty, value.caseInsensitiveCompare("null") != .orderedSame else { return nil }
        return value
    }
}
#endif

enum TaskChatRoutingModel {
    static func interpret(_ context: TaskChatResponder.Context) async -> TaskChatResponder.Interpretation? {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *), SystemLanguageModel.default.isAvailable {
            let session = LanguageModelSession(model: .default, tools: []) { TaskChatResponder.instructions }
            let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: 512)
            if let response = try? await session.respond(to: TaskChatResponder.prompt(for: context),
                                                         generating: TaskChatRoutingResponse.self, options: options) {
                return response.content.interpretation(in: context)
            }
        }
        #endif
        return nil
    }
}
