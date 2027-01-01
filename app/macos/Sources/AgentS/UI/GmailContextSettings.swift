import AgentSCore
import SwiftUI
import UniformTypeIdentifiers

struct GmailContextSettings: View {
    @ObservedObject var runtime: GmailContext
    @State private var address = ""

    @State private var client: URL?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Gmail").font(.headline)
            Text("Sync up to 20 unread or starred inbox messages from the last 30 days. Previews stay in Agent S unless you share them with an agent.")
                .font(.callout).foregroundStyle(.secondary)
            if let account = runtime.account {
                HStack {
                    Text(verbatim: account).textSelection(.enabled)
                    Spacer()
                    Button("Stop Gmail Sync") { runtime.disconnect() }.disabled(runtime.isBusy)
                }
                Text("Refreshes every five minutes. Items you added stay in Action Items.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                TextField("Gmail address", text: $address).textFieldStyle(.roundedBorder)
                Text("First time? Enable the Gmail API and download a Desktop OAuth client from Google Cloud.")
                    .font(.callout)
                Link("Open Google Cloud credentials", destination: URL(string: "https://console.cloud.google.com/apis/credentials")!)
                Button(client?.lastPathComponent ?? "Choose Google JSON file…") {
                    let panel = NSOpenPanel()
                    panel.allowedContentTypes = [.json]
                    if panel.runModal() == .OK { client = panel.url }
                }
                if client != nil {
                    Text("Signing in saves this file as the default gog client, replacing any existing default.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Clear selection") { client = nil }.buttonStyle(.link)
                }
                Button("Sign in with Google") {
                    Task {
                        await runtime.authorize(address, client: client)
                        if runtime.account != nil { address = ""; client = nil }
                    }
                }
                .disabled(GmailInbox.accountAddress(address)?.hasPrefix("-") != false)
                Button("Use an already authorized gog account") {
                    Task {
                        await runtime.connect(address)
                        if runtime.account != nil { address = "" }
                    }
                }
                .buttonStyle(.link)
                .disabled(GmailInbox.accountAddress(address) == nil)
            }
            if runtime.isBusy { ProgressView().controlSize(.small) }
            if let error = runtime.error {
                Text(error).font(.callout).foregroundStyle(.red)
            }
        }.disabled(runtime.isBusy)
    }
}
