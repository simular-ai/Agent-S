import SwiftUI
import UserNotifications

@main
struct AgentSApp: App {
    @StateObject private var model = AppModel()
    @StateObject private var updater = AppUpdater()
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @Environment(\.openWindow) private var openWindow

    private static let mainWindowID = "main"

    var body: some Scene {
        WindowGroup(AppIdentity.displayName, id: Self.mainWindowID) {
            ContentView()
                .environmentObject(model)
                .frame(minHeight: 560)
                .onAppear {
                    delegate.model = model
                    delegate.updater = updater
                    model.openMainWindow = { [openWindow] in openWindow(id: Self.mainWindowID) }
                    model.refreshMacAccess()
                    model.resumeSavedSandboxOnLaunch()
                    Task { await model.slack.start() }
                    model.gmailContext.start()
                    model.githubContext.start()
                    updater.start()
                }
                .onChange(of: model.selectedAgentID) { _, _ in
                    if model.privacy == .thisMac { model.refreshMacAccess() }
                }
        }
        .windowStyle(.hiddenTitleBar)
        // The window is never narrower than its content, so opening the computer panel widens it.
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(after: .appInfo) {
                if updater.isConfigured {
                    Button("Check for Updates…") { updater.checkForUpdates() }
                        .disabled(!updater.canCheckForUpdates)
                }
            }
        }
    }
}

/// Lets Agent S finish saving the sandbox before macOS terminates the app.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, UNUserNotificationCenterDelegate {
    weak var model: AppModel? {
        didSet {
            guard model !== oldValue else { return }
            dockApprovalBadge = model.map(DockApprovalBadge.init)
            if let model, pendingGitHubNotification {
                pendingGitHubNotification = false
                model.githubNotificationOpened = UUID()
            }
        }
    }
    weak var updater: AppUpdater?
    private var dockApprovalBadge: DockApprovalBadge?
    private var terminationPending = false
    private var pendingGitHubNotification = false

    /// Two copies of the app must not share one computer: if the earlier "Saige" build is
    /// running, ask the user to quit it first.
    func applicationDidFinishLaunching(_ notification: Notification) {
        UNUserNotificationCenter.current().delegate = self
        guard GuestFiles.legacyAppRunning else { return }
        let alert = NSAlert()
        alert.messageText = "Quit Saige first"
        alert.informativeText = "Quit Saige, then reopen Agent S to continue using your existing agents and sandbox."
        alert.addButton(withTitle: "Quit Agent S")
        alert.runModal()
        NSApp.terminate(nil)
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter,
                                            willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .list, .sound]
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter,
                                            didReceive response: UNNotificationResponse) async {
        let category = response.notification.request.content.categoryIdentifier
        guard response.actionIdentifier == UNNotificationDefaultActionIdentifier else { return }
        await MainActor.run {
            guard category == GitHubContext.notificationCategory else { return }
            guard let model else {
                pendingGitHubNotification = true
                return
            }
            if NSApp.mainWindow == nil { model.openMainWindow?() }
            model.githubNotificationOpened = UUID()
        }
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        model?.refreshMacAccess()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let model else { return .terminateNow }
        guard !terminationPending else { return .terminateLater }
        terminationPending = true
        Task { @MainActor in
            let updateAllowsQuit = await updater?.waitBeforeQuitting(model) ?? true
            var shouldQuit = false
            if updateAllowsQuit, await model.macOSVM.prepareToQuit() {
                shouldQuit = await model.prepareToQuit()
            }
            terminationPending = false
            sender.reply(toApplicationShouldTerminate: shouldQuit)
        }
        return .terminateLater
    }

    // Keep the app model, agent turns, and guest alive until the user quits the app.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
}
