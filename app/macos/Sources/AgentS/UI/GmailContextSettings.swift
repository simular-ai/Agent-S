import AgentSCore
import SwiftUI

struct GmailContextSettings: View {
    @ObservedObject var runtime: GmailContext
    @State private var address = ""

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
                Link("Set up gog with Google OAuth", destination: URL(string: "https://github.com/openclaw/gogcli#quick-start")!)
                Text("Create a Google Desktop OAuth client with the Gmail API enabled. In Terminal, import the downloaded JSON and authorize your address.")
                    .font(.callout)
                Text(verbatim: """
                gog auth credentials set /path/to/client_secret.json
                gog auth add you@example.com --services gmail --gmail-scope readonly --no-include-granted-scopes
                """)
                    .font(.caption.monospaced()).textSelection(.enabled)
                TextField("Gmail address", text: $address)
                    .textFieldStyle(.roundedBorder)
                Button("Connect Gmail") {
                    Task {
                        await runtime.connect(address)
                        if runtime.account != nil { address = "" }
                    }
                }
                .disabled(runtime.isBusy || GmailInbox.accountAddress(address) == nil)
            }
            if runtime.isBusy { ProgressView().controlSize(.small) }
            if let error = runtime.error {
                Text(error).font(.callout).foregroundStyle(.red)
            }
        }
    }
}
