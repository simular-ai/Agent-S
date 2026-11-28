import SwiftUI
import AgentSCore

/// The Sai harness: the user's Sai API key (Keychain), which Sai computer runs the tasks, and the
/// model. Agent S’s own computer is listed, but Sai can't drive it through the API yet.
struct SaiSettings: View {
    @EnvironmentObject private var model: AppModel
    /// Keys are set in the app's Settings; an agent's settings only show one that is missing.
    var showKey = false

    var body: some View {
        Section("Sai") {
            if let endpoint = model.agent.config.endpoint {
                EndpointKeySettings(endpoint: endpoint, hasKey: model.hasSelectedSaiKey) {
                    Task { await model.refreshSai() }
                }
                .id(endpoint)
            } else if showKey || !model.hasSaiKey {
                KeySetup.sai(model)
            }
            if let status = model.selectedSaiStatus { Text(status).font(.caption).foregroundStyle(.red) }

            Picker("Computer", selection: $model.saiMachine) {
                ForEach(model.selectedSaiMachines) { machine in
                    Text("\(machine.name) · \(machine.kind == "own" ? "your \(machine.os ?? "PC")" : "Sai cloud")\(machine.online ? "" : " (offline)")")
                        .tag(machine.id)
                }
                Text("This Mac's computer (coming: needs the API path)").tag(SaiAPI.localMachine)
                if model.saiMachine.isEmpty { Text("None").tag("") }
                else if model.saiMachine != SaiAPI.localMachine,
                        !model.selectedSaiMachines.contains(where: { $0.id == model.saiMachine }) {
                    Text(model.saiMachine).tag(model.saiMachine)
                }
            }
            Picker("Model", selection: $model.saiModel) {
                ForEach(model.selectedSaiModels) { choice in
                    let title = choice.optionTitle()
                    Text(choice.allowed ? title : "\(title) (not on your plan)").tag(choice.id)
                }
                if !model.selectedSaiModels.contains(where: { $0.id == model.saiModel }) {
                    let title = model.saiModel == "auto" ? "Automatic" : model.saiModel
                    Text("\(title) · Cost unavailable").tag(model.saiModel)
                }
            }
            Button("Refresh") { Task { await model.refreshSai() } }
            Text("Sai runs tasks on the computer you pick using your Sai plan. Model cost tiers show relative credit costs. Your key stays in this Mac’s Keychain.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .task(id: model.selectedAgentID) { await model.refreshSai() }
    }
}
