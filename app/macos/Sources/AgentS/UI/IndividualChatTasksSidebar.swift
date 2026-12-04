import AgentSCore
import SwiftUI

struct IndividualChatTasksSidebar: View {
    @EnvironmentObject private var agent: AgentSession
    @EnvironmentObject private var taskChats: TaskChats
    @Binding var selectedTask: UUID?
    let createTask: (TaskChatMessage) -> Void

    var body: some View {
        let transcript = IndividualTaskTranscript(agent)
        let index = agent.individualTaskIndex
        let activeTask = transcript.activeRequestID.flatMap { id -> UUID? in
            guard case let .linked(task) = index.decisions[id] else { return nil }
            return task
        }
        ChatTasksView(messages: transcript.messages, index: index, selectedTask: $selectedTask,
            isRecognizing: agent.isRecognizingIndividualTasks,
            revealSource: { id in
                if let source = transcript.sourceIDs[id] { agent.revealChatItem(source) }
            },
            createTask: createTask,
            moveToTask: agent.moveIndividualMessage,
            updateTask: agent.updateIndividualTask,
            taskStatus: { $0.status == .open && $0.id == activeTask ? .inProgress : $0.status },
            activeMembers: { $0 == activeTask ? [agent.config.name] : [] },
            mentionRanges: { _ in [] },
            attachmentURL: { taskChats.savedAttachment(for: $0, at: $1, in: agent.id) },
            fileURL: { url, message in
                let location = transcript.locations[message.id] ?? .thisMac
                return taskChats.taskFileURL(url, location: location)
            })
            .task(id: agent.handoffConversationID) { agent.recognizeIndividualTaskHistory() }
    }
}
