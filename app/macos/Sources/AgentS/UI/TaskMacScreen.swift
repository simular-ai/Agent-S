import AppKit
import CoreGraphics
import ScreenCaptureKit
import SwiftUI

/// A local preview of the main display while someone watches a Mac agent in a task.
@MainActor
struct TaskMacScreen: View {
    private enum Status {
        case opening
        case screen(CGImage)
        case permission
        case unavailable(String)
    }

    @State private var status = Status.opening
    @State private var attempt = 0

    var body: some View {
        Group {
            switch status {
            case let .screen(image):
                Image(image, scale: 1, label: Text("Live view of this Mac"))
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .allowsHitTesting(false)
            case .opening:
                ProgressView("Opening this Mac’s screen…")
            case .permission:
                ContentUnavailableView {
                    Label("Screen Recording is required", systemImage: "rectangle.dashed")
                } description: {
                    Text("Allow Agent S to show this Mac’s screen. You may need to reopen the app after granting access.")
                } actions: {
                    Button("Allow Screen Recording") {
                        MacAccess.askForScreenRecording()
                        attempt += 1
                    }
                    .controlSize(.small)
                }
            case let .unavailable(message):
                ContentUnavailableView {
                    Label("Can’t show this Mac’s screen", systemImage: "display")
                } description: {
                    Text(message)
                } actions: {
                    Button("Retry") { attempt += 1 }.controlSize(.small)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .task(id: attempt) { await watch() }
        .onDisappear { status = .opening }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didChangeScreenParametersNotification)) { _ in
            attempt += 1
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if case .permission = status, MacAccess.hasScreenRecording { attempt += 1 }
        }
    }

    private func watch() async {
        guard !Task.isCancelled else { return }
        guard MacAccess.hasScreenRecording else { status = .permission; return }
        status = .opening
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            try Task.checkCancellation()
            guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }),
                  display.width > 0, display.height > 0 else {
                status = .unavailable("The main display isn’t available.")
                return
            }
            let pid = ProcessInfo.processInfo.processIdentifier
            let appIDs = ["ai.simular.agent-s", "ai.simular.agent-s.dev"]
            let agents = content.applications.filter { $0.processID == pid || appIDs.contains($0.bundleIdentifier) }
            let filter = SCContentFilter(display: display, excludingApplications: agents, exceptingWindows: [])
            let config = SCStreamConfiguration()
            let scale = min(1, 1_280.0 / Double(max(display.width, display.height)))
            config.width = max(1, Int(Double(display.width) * scale))
            config.height = max(1, Int(Double(display.height) * scale))
            config.showsCursor = true
            while !Task.isCancelled {
                let frame = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
                try Task.checkCancellation()
                status = .screen(frame)
                try await Task.sleep(for: .milliseconds(650))
            }
        } catch {
            guard !Task.isCancelled else { return }
            status = MacAccess.hasScreenRecording ? .unavailable("Screen capture couldn’t start.") : .permission
        }
    }
}
