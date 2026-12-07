import AgentSCore
import SwiftUI

struct IndividualChatTasksSidebar: View {
    @EnvironmentObject private var agent: AgentSession
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var taskChats: TaskChats
    @AppStorage private var readReceipts: ChatTaskReadReceipts
    @Binding var selectedTask: UUID?
    let createTask: (TaskChatMessage) -> Void

    init(agentID: UUID, selectedTask: Binding<UUID?>, createTask: @escaping (TaskChatMessage) -> Void) {
        _selectedTask = selectedTask
        self.createTask = createTask
        _readReceipts = AppStorage(wrappedValue: ChatTaskReadReceipts(), "individualTaskReadReplies.\(agentID)")
    }

    var body: some View {
        let transcript = IndividualTaskTranscript(agent)
        let index = agent.individualTaskIndex
        let activeTask = transcript.activeRequestID.flatMap(index.taskID(forRequest:))
        ChatTasksView(messages: transcript.messages, index: index, selectedTask: $selectedTask,
            readReceipts: $readReceipts,
            isRecognizing: agent.isRecognizingIndividualTasks,
            revealSource: { id in
                if let source = transcript.sourceIDs[id] { agent.revealChatItem(source) }
            },
            createTask: createTask,
            moveToTask: agent.moveIndividualMessage,
            updateTask: agent.updateIndividualTask,
            taskStatus: { $0.status == .open && $0.id == activeTask ? .inProgress : $0.status },
            activeMembers: { $0 == activeTask ? [agent.config.name] : [] },
            mentionFormatting: nil,
            attachmentURL: { taskChats.savedAttachment(for: $0, at: $1, in: agent.id) },
            fileURL: { url, message in
                let location = transcript.locations[message.id] ?? .thisMac
                return taskChats.taskFileURL(url, location: location)
            },
            sourceIDs: transcript.sourceIDs)
            .environment(\.requestEmailSend) { _, draft in model.requestEmailSend(draft, to: agent) }
            .task(id: agent.handoffConversationID) { agent.recognizeIndividualTaskHistory() }
    }
}
