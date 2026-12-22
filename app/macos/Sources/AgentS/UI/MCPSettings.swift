import SwiftUI
import AgentSCore

struct MCPSettings: View {
    @EnvironmentObject private var model: AppModel
    @State private var selected: UUID?

    var body: some View {
        Section("MCP Servers") {
            let agents = model.agents.filter { $0.config.privacy == .thisMac && $0.config.harness != .sai }
            ForEach(agents) { agent in
                LabeledContent(agent.config.name) {
                    Button("Manage Servers…") { selected = agent.id }
                        .sheet(isPresented: Binding(get: { selected == agent.id }, set: { if !$0 { selected = nil } })) {
                            MCPAgentSettings(agent: agent.id, name: agent.config.name)
                        }
                }
            }
            Text("Available to Codex, Claude Code and DeepSeek on This Mac. Each agent starts with no access.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct MCPAgentSettings: View {
    let agent: UUID
    let name: String
    @Environment(\.dismiss) private var dismiss
    @State private var servers = [MCPServer]()
    @State private var editing: MCPServer?
    @State private var error = ""

    var body: some View {
        VStack {
            Text("MCP Servers · \(name)").font(.headline)
            List(servers) { server in
                HStack {
                    Text(server.name)
                    Spacer()
                    Text(server.enabled ? "\(server.allowed.count) allowed" : "Disabled").foregroundStyle(.secondary)
                    Button("Configure…") { editing = server }
                }
            }
            if !error.isEmpty { Text(error).foregroundStyle(.red) }
            HStack {
                Button("Add Server…") { editing = MCPServer() }.disabled(!error.isEmpty)
                Spacer()
                Button("Done") { dismiss() }
            }
        }
        .padding().frame(width: 480, height: 350)
        .onAppear {
            do { servers = try MCPServer.load(agent) }
            catch { self.error = "Couldn’t read the MCP configuration from Keychain." }
        }
        .sheet(item: $editing) { server in
            MCPServerEditor(draft: server, existing: servers.contains(server)) { replacement in
                var updated = servers.filter { $0.id != server.id }
                if let replacement {
                    guard !updated.contains(where: { $0.name == replacement.name }) else { return "Choose a unique name." }
                    updated.append(replacement)
                }
                do { try MCPServer.save(updated, agent: agent) }
                catch { return "Couldn’t update Keychain." }
                servers = updated
                return ""
            }
        }
    }
}

private struct MCPServerEditor: View {
    @State var draft: MCPServer
    let existing: Bool
    let commit: (MCPServer?) -> String
    @Environment(\.dismiss) private var dismiss
    @State private var tools = [String]()
    @State private var busy = false
    @State private var error = ""
    @State private var removing = false

    var body: some View {
        VStack {
            Form {
                Section("Connection") {
                    TextField("Server name", text: $draft.name)
                    Picker("Transport", selection: $draft.local) {
                        Text("Streamable HTTP").tag(false)
                        Text("Local stdio").tag(true)
                    }
                    if draft.local {
                        TextField("Absolute executable path", text: $draft.endpoint)
                        TextField("Arguments as a JSON array", text: $draft.arguments)
                        TextField("Token variable ending in _TOKEN or _KEY", text: $draft.tokenVariable)
                        Text("Discovery runs this executable with your Mac account’s permissions. Only run trusted programs.")
                            .foregroundStyle(.secondary)
                    } else {
                        TextField("HTTPS URL or local HTTP URL", text: $draft.endpoint)
                    }
                    SecureField(draft.local ? "Optional token" : "Optional bearer token", text: $draft.token)
                    Text("Stored in Keychain. Changing the connection clears tool access.").font(.caption)
                }
                Section("Access") {
                    Button(busy ? "Connecting…" : "Discover Tools") {
                        busy = true
                        error = ""
                        Task {
                            defer { busy = false }
                            do {
                                let result = try await CustomMCP(draft).execute()
                                let entries = result["tools"] as? [[String: Any]] ?? []
                                tools = Set(entries.compactMap { $0["name"] as? String }.filter { !$0.isEmpty }).sorted()
                                draft.allowed.formIntersection(tools)
                                if tools.isEmpty { error = "No tools found." }
                            } catch { self.error = "Discovery failed. Check the connection and credentials." }
                        }
                    }.disabled(!draft.valid)
                    ForEach(tools, id: \.self) { tool in
                        Toggle(tool, isOn: Binding(get: { draft.allowed.contains(tool) }, set: { allowed in
                            if allowed { draft.allowed.insert(tool) } else { draft.allowed.remove(tool) }
                        }))
                    }
                    Toggle("Enable selected tools for this agent", isOn: $draft.enabled).disabled(draft.allowed.isEmpty)
                    Text("Agent S asks before each tool call. Tool results are shared with the model.").font(.caption)
                }
            }
            .formStyle(.grouped).disabled(busy)
            .onAppear { tools = draft.allowed.sorted() }
            .onChange(of: [draft.endpoint, draft.arguments, draft.token, draft.tokenVariable, String(draft.local)]) {
                tools = []
                draft.allowed = []
                draft.enabled = false
            }
            .onChange(of: draft.endpoint) { draft.token = "" }
            .onChange(of: draft.local) { draft.endpoint = ""; draft.token = ""; draft.arguments = "[]" }
            .onChange(of: draft.allowed) { if draft.allowed.isEmpty { draft.enabled = false } }
            if !error.isEmpty { Text(error).foregroundStyle(.red) }
            HStack {
                if existing {
                    Button("Remove…", role: .destructive) { removing = true }
                        .confirmationDialog("Remove this server and its credentials?", isPresented: $removing) {
                            Button("Remove", role: .destructive) { finish(nil) }
                        }
                }
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Save") { finish(draft) }.disabled(!draft.valid || busy)
            }.padding()
        }.frame(width: 540, height: 570)
    }

    private func finish(_ server: MCPServer?) {
        error = commit(server)
        if error.isEmpty { dismiss() }
    }
}
