import SwiftUI
import AgentSCore

struct AgentMemoryView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var agent: AgentSession
    @State private var showPrivate = false

    var body: some View {
        let route = model.memoryRoute(for: agent)
        let scope: AgentMemoryScope = showPrivate || !route.allowsMemory ? .private : .route(route)
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Memory").font(.headline).accessibilityAddTraits(.isHeader)
                Spacer()
                if route.allowsMemory {
                    Picker("Visibility", selection: $showPrivate) {
                        Text("Agent").tag(false)
                        Text("Private").tag(true)
                    }.labelsHidden().pickerStyle(.segmented).fixedSize()
                }
            }
            Text(scope == .private ? "Only you can see this text." :
                 "Shared with \(route.displayName). Updates after successful replies.")
                .font(.caption).foregroundStyle(.secondary)
            MemoryDocumentEditor(memory: agent.memory, scope: scope) { text, restoring in
                try agent.saveDocument(text, scope: scope, restoring: restoring)
            }
                .id(agent.id.uuidString + (showPrivate ? "private" : route.continuationKey))
            if let error = agent.memoryError {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        }
    }
}

struct MemoryDocumentEditor: View {
    let memory: AgentMemory
    let scope: AgentMemoryScope
    var mentionFormatting: ChatMentionFormatting? = nil
    @State private var original: String?
    @State private var draft = ""
    let commit: (String, Bool) throws -> Void
    @State private var failure: String?
    @State private var preview: AgentMemory.Snapshot?

    var body: some View {
        let versions = memory.versions(scope)
        let text = memory.document(scope)
        let editing = original != nil
        let conflict = editing && original != text
        HStack {
            if editing {
                Button("Cancel") { original = nil; failure = nil; draft = "" }
                Button("Done") {
                    if draft == text { original = nil }
                    else { save(draft) }
                }.disabled(conflict || draft.utf8.count > AgentMemory.documentLimit)
            } else {
                Button("Edit") { original = text; draft = text; failure = nil }
            }
            Spacer()
            Menu("History") {
                ForEach(versions.dropFirst()) { version in
                    Button(version.date.formatted(date: .abbreviated, time: .standard)) { preview = version }
                }
            }.fixedSize().disabled(editing || versions.count < 2)
        }.font(.caption).foregroundStyle(.secondary)
        .sheet(item: $preview) { version in
            VStack(alignment: .leading, spacing: 14) {
                Text(version.date.formatted()).font(.headline)
                ScrollView { Text(version.text.isEmpty ? "(Empty)" : version.text).textSelection(.enabled) }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                HStack {
                    Spacer()
                    Button("Cancel") { preview = nil }
                    Button("Restore") { save(version.text, restoring: true); preview = nil }
                }
            }.padding().frame(width: 440, height: 360)
        }
        if editing {
            TextEditor(text: $draft)
                .font(.body).padding(6).frame(minHeight: 260)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(.quaternary))
                .accessibilityLabel("Memory document")
            if conflict {
                Text("Memory changed while you were editing. Copy your edits, then cancel to see the latest version.")
                    .font(.caption).foregroundStyle(.orange)
            }
        } else if text.isEmpty {
            Text("No memory yet.").foregroundStyle(.secondary)
        } else {
            ScrollView {
                ChatMarkdown(markdown: text, mentionFormatting: mentionFormatting)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }.frame(minHeight: 160, maxHeight: 360)
        }
        if let current = versions.first {
            HStack {
                Text(current.automatic ? "Agent updated" : "Saved")
                Text(current.date.formatted(date: .abbreviated, time: .shortened))
            }.font(.caption).foregroundStyle(.secondary)
        }
        if (editing ? draft : text).utf8.count > AgentMemory.documentLimit {
            Text("Shorten to \(AgentMemory.documentLimit) UTF-8 bytes to save.")
                .font(.caption).foregroundStyle(.orange)
        }
        if let failure { Text(failure).font(.caption).foregroundStyle(.red) }
    }

    private func save(_ text: String, restoring: Bool = false) {
        guard text.utf8.count <= max(memory.document(scope).utf8.count, AgentMemory.documentLimit) else {
            failure = "Memory is limited to \(AgentMemory.documentLimit) UTF-8 bytes."
            return
        }
        do {
            try commit(text, restoring)
            original = nil
            draft = ""
            failure = nil
        } catch { failure = error.localizedDescription }
    }
}
