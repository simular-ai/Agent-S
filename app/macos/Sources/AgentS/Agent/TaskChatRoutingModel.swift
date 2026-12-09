import AgentSCore
#if canImport(FoundationModels)
import FoundationModels

@available(macOS 26.0, *)
@Generable
private struct TaskChatRoutingResponse {
    var intent: String
    var relatedMessageID: String?
    var contributorMessageIDs: [String]
    var suitableMemberIDs: [String]
    var bestFitMemberIDs: [String]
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
                return TaskChatResponder.interpretation(from: response.content.generatedContent.jsonString, in: context)
            }
        }
        #endif
        return nil
    }
}
