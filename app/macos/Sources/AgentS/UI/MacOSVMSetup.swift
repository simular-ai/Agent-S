import SwiftUI

struct MacOSVMSetup: View {
    @ObservedObject var vm: MacOSVM

    var body: some View {
        LabeledContent {
            if let activity = vm.activity {
                VStack(alignment: .trailing, spacing: 8) {
                    HStack {
                        if vm.downloadProgress == nil {
                            ProgressView().controlSize(.small)
                        }
                        Text(activity)
                    }
                    switch vm.downloadProgress {
                    case .waitingForResponse:
                        ProgressView()
                            .progressViewStyle(.linear)
                            .accessibilityLabel(activity)
                    case let .percent(value):
                        ProgressView(value: Double(value), total: 100) {
                            Text(Double(value) / 100, format: .percent)
                                .monospacedDigit()
                        }
                        .accessibilityLabel(activity)
                    case nil:
                        EmptyView()
                    }
                    if !vm.isInstalled {
                        Button("Cancel Setup") { vm.cancelSetup() }
                    }
                }
            } else if let error = vm.error {
                VStack(alignment: .trailing, spacing: 8) {
                    Text(error)
                        .multilineTextAlignment(.trailing)
                        .textSelection(.enabled)
                    Button("Try Again") { vm.open() }
                }
            } else if vm.isRunning || vm.isInstalled {
                Button(vm.isRunning ? "Show Desktop" : "Start macOS") { vm.open() }
            }
        } label: {
            Text("macOS Desktop")
        }
        Text("To run agents on this desktop, use Agent S inside the sandbox.")
            .font(.caption)
            .foregroundStyle(.secondary)
    }
}
