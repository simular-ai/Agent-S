import SwiftUI
import AgentSCore

/// The group's assignment memory, shown as a sidebar tab instead of a sheet so it can be read
/// beside the conversation it explains.
struct TaskChatAssignmentMemory: View {
    @EnvironmentObject private var taskChats: TaskChats
    @State private var showAssignments = false
    @State private var confirmClear = false
    @State private var failure: String?
    let roomID: UUID

    var body: some View {
        let room = taskChats.rooms.first { $0.id == roomID }
        let memory = room?.assignmentMemory ?? []
        let lessons = memory.filter { !$0.isLegacyAutomaticExample }
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text("Group memory").font(.headline)
                Text("Shared with all members. You can edit it here, and agents can update it after replies.")
                    .font(.caption).foregroundStyle(.secondary)
                MemoryDocumentEditor(memory: room?.sharedMemory ?? AgentMemory(), scope: .private,
                                     mentionFormatting: room?.mentionFormatting) { text, restoring in
                    try taskChats.saveGroupMemory(text, in: roomID, restoring: restoring)
                }
                .id(roomID)
                Divider()
                DisclosureGroup("Assignment rules", isExpanded: $showAssignments) {
                    VStack(alignment: .leading, spacing: 14) {
                        if lessons.isEmpty {
                            Text("Agent S can learn a routing rule after an agent finishes a task with a clear match.")
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        } else {
                            ForEach(lessons.reversed()) { lesson in
                                row(lesson, room: room)
                            }
                            Text("Else use normal task assignment.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if let failure {
                    Text(verbatim: failure).font(.caption).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 14).padding(.bottom, 8)
                }
                Divider()
                HStack {
                    Button("Clear assignment rules…") { confirmClear = true }
                        .disabled(memory.isEmpty)
                    Spacer()
                }
                .padding(14)
                }
            }.padding(14)
        }
        .alert("Clear assignment memory?", isPresented: $confirmClear) {
            Button("Cancel", role: .cancel) {}
            Button("Clear", role: .destructive) {
                if !taskChats.clearAssignmentMemory(in: roomID) {
                    failure = taskChats.error ?? "Couldn’t clear assignment memory."
                } else {
                    failure = nil
                }
            }
        } message: {
            Text("This removes all saved assignment preferences for this group.")
        }
    }

    private func row(_ lesson: TaskChatResponder.AssignmentLesson, room: TaskChatRoom?) -> some View {
        let candidates = if let room, let message = room.messages.first(where: { $0.id == lesson.id }) {
            taskChats.assignmentCandidates(for: message, in: room)
        } else {
            [TaskChatMember]()
        }
        let member = room?.members.first { $0.id == lesson.preferredResponderID }
        return VStack(alignment: .leading, spacing: 5) {
            Text(verbatim: lesson.condition.map { "If \($0.text)" } ?? "If the request is similar to “\(lesson.request)”")
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            HStack {
                Menu {
                    ForEach(candidates) { candidate in
                        Button {
                            let saved = taskChats.rememberAssignment(for: lesson.id,
                                responderID: candidate.id, in: roomID)
                            failure = saved ? nil : taskChats.error ?? "Couldn’t save the assignment."
                        } label: {
                            if candidate.id == lesson.preferredResponderID {
                                Label(candidate.name, systemImage: "checkmark")
                            } else {
                                Text(verbatim: candidate.name)
                            }
                        }
                    }
                } label: {
                    Text(verbatim: member.map { "Then assign to \($0.name) (@\($0.handle))" } ?? "Then assign to an unavailable agent")
                }
                .disabled(candidates.isEmpty)
                Spacer()
                Button("Remove", role: .destructive) {
                    let removed = taskChats.removeAssignment(lesson.id, in: roomID)
                    failure = removed ? nil : taskChats.error ?? "Couldn’t remove the assignment."
                }
            }
            if lesson.automaticallyLearned == true {
                Text("Learned automatically").font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}
