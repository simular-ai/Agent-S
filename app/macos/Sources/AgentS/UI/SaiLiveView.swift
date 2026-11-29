import SwiftUI
import WebKit
import AgentSCore

/// The chosen Sai computer's screen, from the Sai API's live page. The page's address carries a
/// session token, so it goes to the web view only.
struct SaiLiveView: View {
    @EnvironmentObject private var agent: AgentSession

    var body: some View {
        SaiComputerScreen(config: agent.config, isRunning: agent.isRunning, showsControls: true)
    }
}

struct TaskSaiScreen: View {
    @EnvironmentObject private var model: AppModel
    let config: AgentConfig
    let isRunning: Bool
    var takesOver = false
    var onScreenAvailability: (Bool) -> Void = { _ in }

    var body: some View {
        SaiComputerScreen(config: config, isRunning: isRunning, showsControls: false, takesOver: takesOver,
                          onScreenAvailability: onScreenAvailability)
            .id(SaiScreenID(endpoint: config.saiEndpoint, machine: config.saiMachine,
                            keyRevision: model.saiKeyRevision(for: config.saiEndpoint)))
    }
}

private struct SaiScreenID: Hashable {
    let endpoint: URL
    let machine: String
    let keyRevision: Int
}

private struct SaiComputerScreen: View {
    @EnvironmentObject private var model: AppModel
    let config: AgentConfig
    let isRunning: Bool
    let showsControls: Bool
    var takesOver = false
    var onScreenAvailability: (Bool) -> Void = { _ in }

    private enum Phase {
        case opening, waiting, starting, live(URL), failed(String)
    }

    @State private var phase: Phase = .opening
    @State private var attempt = 0
    @State private var fresh = false
    @State private var wakeRequested = false
    @State private var lastNewLink: Date?

    private var endpoint: URL { config.saiEndpoint }
    private var machine: String { config.saiMachine }
    private var hasKey: Bool { model.hasSaiKey(for: endpoint) }
    private var revision: Int { model.saiKeyRevision(for: endpoint) }
    private var computer: SaiAPI.Machine? { model.saiComputer(for: machine, endpoint: endpoint) }
    private var screenState: SaiAPI.ScreenState { model.saiScreenState(for: machine, endpoint: endpoint) }
    private var machineName: String { computer?.name ?? machine }
    private var isOwnComputer: Bool { computer?.kind == "own" }
    private var screenReady: Bool {
        guard hasKey, !machine.isEmpty, machine != SaiAPI.localMachine, case .live = phase else { return false }
        return true
    }

    var body: some View {
        Group {
            if !hasKey || machine.isEmpty || machine == SaiAPI.localMachine {
                let description = if showsControls { model.chatBlocker ?? "" }
                    else if hasKey { "Choose a Sai computer in agent settings." }
                    else { "Add the Sai API key in agent settings." }
                ContentUnavailableView("No Sai computer", systemImage: "display",
                                       description: Text(description))
            } else {
                switch phase {
                case .opening:
                    ProgressView("Opening \(machineName)…")
                case .starting:
                    ProgressView("Starting \(machineName)…")
                case .waiting:
                    sleepingComputer
                case .live(let url):
                    LiveWebView(url: url, key: showsControls ? SaiScreenID(endpoint: endpoint, machine: machine, keyRevision: revision) : nil,
                                usesTemporaryData: !showsControls || config.endpoint != nil,
                                allowsInput: showsControls || (takesOver && !isRunning),
                                onNeedsNewLink: newLink, onComputerStopped: computerStopped)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.hairline))
                case .failed(let failure):
                    ContentUnavailableView {
                        Label("Can't show \(machineName)", systemImage: "display")
                    } description: {
                        Text(failure)
                    } actions: {
                        Button("Try again") { attempt += 1 }
                    }
                }
            }
        }
        .padding(showsControls ? 16 : 0)
        .task(id: attempt) { await load() }
        .onChange(of: isRunning) { _, running in
            guard running else { return }
            switch phase {
            case .opening, .waiting, .failed: attempt += 1
            case .starting, .live: break
            }
        }
        .onChange(of: screenReady, initial: true) { _, ready in
            if !showsControls { onScreenAvailability(ready) }
        }
        .onDisappear {
            if !showsControls { onScreenAvailability(false) }
        }
    }

    private var sleepingComputer: some View {
        ContentUnavailableView {
            if screenState == .asleep {
                Label("\(machineName) is asleep", systemImage: "moon.zzz")
            } else {
                Label("\(machineName) is offline", systemImage: "display")
            }
        } description: {
            Text(isOwnComputer
                 ? "Open Sai on that computer, then try again."
                 : "Send Sai a message to start the computer. Its screen will connect when it’s ready.")
        } actions: {
            if showsControls, !isOwnComputer, computer?.canWake == true {
                Button("Wake computer") {
                    wakeRequested = true
                    phase = .starting
                    attempt += 1
                }
            }
            Button("Try again") { attempt += 1 }
        }
    }

    /// The page says its link is used up or expired: make a new one, at most every two minutes.
    private func newLink() {
        guard case .live = phase else { return }
        if let lastNewLink, Date().timeIntervalSince(lastNewLink) < 120 { return }
        lastNewLink = Date()
        fresh = true
        attempt += 1
    }

    private func computerStopped() {
        guard case .live = phase else { return }
        fresh = true
        attempt += 1
    }

    private func showWaiting() {
        let state = computer?.screenState
        model.noteSaiScreenState(isOwnComputer || state == .offline ? .offline : .asleep, for: machine, endpoint: endpoint)
        phase = .waiting
    }

    private func load() async {
        let revision = self.revision
        let wake = showsControls && wakeRequested
        wakeRequested = false

        func isCurrent() -> Bool {
            !Task.isCancelled && (!showsControls || model.selectedAgentID == config.id)
                && hasKey && self.revision == revision
        }
        guard isCurrent(), !machine.isEmpty, machine != SaiAPI.localMachine else { return }

        let state = screenState
        let forceFresh = fresh || wake || state == .asleep || state == .offline || state == .starting
        let deadline = ContinuousClock.now + .seconds(180)
        var delay = 2
        var checkedInventory = false
        var starting = wake || state == .starting
        phase = starting ? .starting : .opening

        do {
            if wake {
                model.noteSaiScreenState(.starting, for: machine, endpoint: endpoint)
                try await SaiAPI.wake(machine: machine, endpoint: endpoint)
            }
            while isCurrent() {
                do {
                    let next = try await SaiAPI.liveURL(machine: machine, fresh: forceFresh, keyRevision: revision,
                                                        endpoint: endpoint)
                    guard isCurrent() else { return }
                    guard let next else {
                        phase = .failed("Sai didn't return a live view for this computer.")
                        return
                    }
                    fresh = false
                    model.noteSaiScreenState(.running, for: machine, endpoint: endpoint)
                    phase = .live(next)
                    return
                } catch let failure as SaiAPI.Failure where failure.isMachineNotRunning {
                    guard isCurrent() else { return }
                    fresh = true
                    if !checkedInventory {
                        checkedInventory = true
                        await model.refreshSaiComputers(endpoint: endpoint)
                        guard isCurrent() else { return }
                    }
                    starting = starting || isRunning || computer?.screenState == .starting
                    guard !isOwnComputer, starting, ContinuousClock.now < deadline else {
                        showWaiting()
                        return
                    }
                    model.noteSaiScreenState(.starting, for: machine, endpoint: endpoint)
                    phase = .starting
                    try await Task.sleep(for: .seconds(delay))
                    delay = min(delay * 2, 12)
                }
            }
        } catch {
            guard isCurrent() else { return }
            if starting { model.noteSaiScreenState(.unknown, for: machine, endpoint: endpoint) }
            phase = .failed(error.localizedDescription)
        }
    }
}

/// A live screen page. One web view is kept per computer for the whole launch, so closing the
/// panel, switching agents or maximizing never reconnects. The page's own reconnects are paced:
/// a dropped connection retries after 3 s, 10 s, 30 s, then every minute; "too many requests"
/// waits a minute; a used-up or expired link asks the app for a new one.
private struct LiveWebView: NSViewRepresentable {
    let url: URL
    /// Direct chat keeps its web view. Task previews each own their own, read-only web view.
    let key: SaiScreenID?
    var usesTemporaryData = false
    var allowsInput = true
    var onNeedsNewLink: () -> Void = {}
    var onComputerStopped: () -> Void = {}

    @MainActor private static var views: [SaiScreenID: (view: WKWebView, coordinator: Coordinator)] = [:]

    /// Centers the Guacamole display at its existing scale, which the page uses to map input.
    /// Set element styles directly so the hosted page's policy can keep blocking inline stylesheets.
    private static let previewLayout = """
    (() => {
      const screen = document.querySelector("main#screen.screen");
      const status = document.querySelector("header.bar #status");
      if (!screen || !status) return;

      Object.assign(screen.style, {
        display: "flex",
        alignItems: "center",
        justifyContent: "center"
      });
      const keepDisplaySize = () => {
        const display = screen.firstElementChild;
        if (display) display.style.flex = "none";
      };
      new MutationObserver(keepDisplaySize).observe(screen, { childList: true });
      keepDisplaySize();

      Object.assign(status.style, {
        minWidth: "0",
        whiteSpace: "nowrap",
        overflow: "hidden",
        textOverflow: "ellipsis"
      });
      const title = status.parentElement.querySelector(".title");
      if (title) {
        title.style.whiteSpace = "nowrap";
        const compact = window.matchMedia("(max-width: 500px)");
        const updateTitle = () => { title.hidden = compact.matches; };
        compact.addEventListener("change", updateTitle);
        updateTitle();
      }
    })();
    """

    /// Watches the Sai live page's notice and presses its own Try again on a schedule.
    private static let pacer = """
    (() => {
      const delays = [3000, 10000, 30000, 60000];
      let failures = 0, timer = null, asked = false;
      const tell = (what) => window.webkit.messageHandlers.saiLive.postMessage(what);
      const check = () => {
        const notice = document.getElementById("notice");
        const retry = document.getElementById("retry");
        if (!notice) return;
        if (notice.hidden) { failures = 0; asked = false; if (timer) { clearTimeout(timer); timer = null; } return; }
        if (timer) return;
        const text = (document.getElementById("notice-text") || notice).textContent || "";
        if (/computer is not running|machine[_ -]not[_ -]running|computer is asleep/i.test(text)) {
          if (!asked) { asked = true; tell("computer-stopped"); }
          return;
        }
        if (/expired|revoked|too many sessions|ask for a new one|incomplete/i.test(text)) {
          if (!asked) { asked = true; tell("new-link"); }
          return;
        }
        if (!retry || retry.hidden) return;
        const wait = /too many requests/i.test(text) ? 65000 : delays[Math.min(failures, delays.length - 1)];
        failures += 1;
        timer = setTimeout(() => { timer = null; retry.click(); }, wait);
      };
      new MutationObserver(check).observe(document.documentElement, { attributes: true, childList: true, subtree: true, characterData: true });
      check();
    })();
    """

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> LiveContainer {
        let container = LiveContainer()
        attach(to: container)
        container.setAllowsInput(allowsInput)
        return container
    }

    func updateNSView(_ container: LiveContainer, context: Context) {
        attach(to: container)
        container.setAllowsInput(allowsInput)
    }

    static func dismantleNSView(_ container: LiveContainer, coordinator: Coordinator) {
        container.onMount = {}
        guard let preview = container.preview else { return }
        container.setAllowsInput(false)
        preview.view.stopLoading()
        preview.view.configuration.userContentController.removeScriptMessageHandler(forName: "saiLive")
        preview.view.removeFromSuperview()
        container.preview = nil
    }

    /// Direct chat can move a persistent screen between layouts. A task preview stays with its container.
    private func attach(to container: LiveContainer) {
        let entry: (view: WKWebView, coordinator: Coordinator)
        if let key, let kept = Self.views[key] {
            entry = kept
        } else if let preview = container.preview {
            entry = preview
        } else {
            let coordinator = Coordinator()
            let configuration = WKWebViewConfiguration()
            if usesTemporaryData { configuration.websiteDataStore = .nonPersistent() }
            configuration.userContentController.addUserScript(
                WKUserScript(source: Self.previewLayout, injectionTime: .atDocumentEnd, forMainFrameOnly: true))
            configuration.userContentController.addUserScript(
                WKUserScript(source: Self.pacer, injectionTime: .atDocumentEnd, forMainFrameOnly: true))
            configuration.userContentController.add(coordinator, name: "saiLive")
            let view = key == nil ? PreviewWebView(frame: .zero, configuration: configuration)
                : WKWebView(frame: .zero, configuration: configuration)
            entry = (view, coordinator)
            if let key { Self.views[key] = entry }
            else { container.preview = entry }
        }
        entry.coordinator.onNeedsNewLink = onNeedsNewLink
        entry.coordinator.onComputerStopped = onComputerStopped
        let view = entry.view
        let coordinator = entry.coordinator
        container.onMount = { [weak view, weak coordinator] in
            if let view { coordinator?.deliverNotice(from: view) }
        }
        if view.superview !== container {
            view.removeFromSuperview()
            view.frame = container.bounds
            view.autoresizingMask = [.width, .height]
            container.addSubview(view)
        }
        if coordinator.loaded != url {
            coordinator.loaded = url
            coordinator.pendingNotice = nil
            view.load(URLRequest(url: url))
        } else {
            coordinator.deliverNotice(from: view)
        }
    }

    final class LiveContainer: NSView {
        var onMount: () -> Void = {}
        private var allowsInput = false
        var preview: (view: WKWebView, coordinator: Coordinator)?

        func setAllowsInput(_ enabled: Bool) {
            allowsInput = enabled
            (preview?.view as? PreviewWebView)?.allowsInput = enabled
            if !enabled, let window, let responder = window.firstResponder as? NSView, responder.isDescendant(of: self) {
                window.makeFirstResponder(nil)
            }
        }

        override func hitTest(_ point: NSPoint) -> NSView? {
            allowsInput ? super.hitTest(point) : nil
        }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if window != nil { onMount() }
        }
    }

    private final class PreviewWebView: WKWebView {
        var allowsInput = false
        override var acceptsFirstResponder: Bool { allowsInput && super.acceptsFirstResponder }
    }

    final class Coordinator: NSObject, WKScriptMessageHandler {
        var loaded: URL?
        var pendingNotice: String?
        var onNeedsNewLink: () -> Void = {}
        var onComputerStopped: () -> Void = {}

        func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
            guard message.name == "saiLive", let event = message.body as? String,
                  let view = message.webView, message.frameInfo.isMainFrame else { return }
            pendingNotice = event
            deliverNotice(from: view)
        }

        func deliverNotice(from view: WKWebView) {
            guard pendingNotice != nil else { return }
            DispatchQueue.main.async { [weak view] in
                guard view?.window != nil, let event = self.pendingNotice else { return }
                self.pendingNotice = nil
                switch event {
                case "new-link": self.onNeedsNewLink()
                case "computer-stopped": self.onComputerStopped()
                default: break
                }
            }
        }
    }
}

/// The box's screen, view-only: screenshots taken with the user's box key every couple of seconds
/// while the box is awake (no sign-in needed). A sleeping box is left asleep. "Open" shows the
/// box's live page on box.simular.ai, where the person can type (it asks them to sign in).
struct BoxLiveView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        let config = model.agent.config
        let route = BoxScreenID(config: config, keyRevision: model.boxKeyRevision(for: config.boxEndpoint))
        BoxComputerScreen(config: config, route: route, isRunning: model.agent.isRunning, showsControls: true)
            .id(route)
    }
}

struct TaskBoxScreen: View {
    @EnvironmentObject private var model: AppModel
    let config: AgentConfig
    let isRunning: Bool
    var takesOver = false
    let roomID: UUID
    var onScreenAvailability: (Bool) -> Void = { _ in }

    var body: some View {
        let route = BoxScreenID(config: config, keyRevision: model.boxKeyRevision(for: config.boxEndpoint))
        BoxComputerScreen(config: config, route: route, isRunning: isRunning, showsControls: false, takesOver: takesOver,
                          groupRoomID: roomID, onScreenAvailability: onScreenAvailability)
            .id(route)
            .id(roomID)
    }
}

private struct BoxScreenID: Hashable {
    let endpoint: URL?
    let name: String?
    let keyRevision: Int

    init(config: AgentConfig, keyRevision: Int) {
        let name = config.boxName?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.endpoint = config.boxEndpoint
        self.name = name?.isEmpty == false ? name : nil
        self.keyRevision = keyRevision
    }
}

private struct BoxComputerScreen: View {
    @EnvironmentObject private var model: AppModel
    let config: AgentConfig
    let route: BoxScreenID
    let isRunning: Bool
    let showsControls: Bool
    var takesOver = false
    var groupRoomID: UUID? = nil
    var onScreenAvailability: (Bool) -> Void = { _ in }

    @State private var image: NSImage?
    @State private var asleep = false
    @State private var failure: String?
    @State private var viewURL: URL?
    @State private var waking = false
    @State private var attempt = 0
    /// Whether the person's input goes to the box. Off while the agent works.
    @State private var takeOver = false
    /// Inputs run one at a time, in order.
    @State private var inputs: Task<Void, Never>?
    @State private var queuedInputs: [QueuedInput] = []
    @State private var inputGeneration = UUID()

    private var hasKey: Bool { model.hasBoxKey(for: config) }
    private var screenReady: Bool { hasKey && image != nil && failure == nil && !asleep }
    private var box: String? { route.name }
    private var endpoint: URL? { route.endpoint }
    private var computerID: TaskComputerID { .box(endpoint: endpoint ?? AgentEndpoint.boxDefault, name: box) }
    private var groupControlID: UUID? {
        groupRoomID.flatMap { model.groupComputerControlID(computerID, in: $0) }
    }
    private var requestsControl: Bool { showsControls ? takeOver : takesOver && !isRunning }
    private var controlling: Bool {
        requestsControl && !isRunning && !asleep && hasKey && (showsControls || (failure == nil && groupControlID != nil))
    }
    private var canSendInput: Bool {
        guard controlling, model.boxKeyRevision(for: endpoint) == route.keyRevision else { return false }
        guard showsControls else { return true }
        let agent = model.agent
        return agent.id == config.id && !agent.isRunning
            && BoxScreenID(config: agent.config, keyRevision: route.keyRevision) == route
    }

    private struct QueuedInput {
        let action: [String: Any]
        let controlID: UUID?
    }

    private struct Poll: Hashable {
        let attempt: Int
        let isRunning: Bool
        let hasKey: Bool
        let takesOver: Bool
    }

    var body: some View {
        Group {
            if let image, showsControls || (failure == nil && !asleep) {
                Group {
                    if showsControls || controlling { BoxScreen(image: image, control: controlling, send: send) }
                    else { Image(nsImage: image).resizable().scaledToFit().accessibilityLabel("Box screen") }
                }
                    .aspectRatio(image.size, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12)
                        .stroke(controlling ? Theme.accent : Theme.hairline, lineWidth: controlling ? 2 : 1))
                    .overlay(alignment: .topTrailing) {
                        HStack(spacing: 8) {
                            if asleep {
                                Text("Asleep").font(.caption)
                            } else if isRunning && showsControls {
                                Text("The agent is working").font(.caption)
                            } else if showsControls {
                                Toggle("Take over", isOn: $takeOver).toggleStyle(.switch).controlSize(.mini).font(.caption)
                                    .accessibilityLabel("Take over the Box")
                                    .help(controlling ? "Release control and return to watching" : "Control the Box with your keyboard and mouse")
                            }
                            if showsControls, let viewURL {
                                Link("Open", destination: viewURL).font(.caption.weight(.medium))
                                    .help("Open the box in your browser")
                            }
                        }
                        .padding(.horizontal, showsControls ? 8 : 0)
                        .padding(.vertical, showsControls ? 4 : 0)
                        .background(.thinMaterial, in: Capsule())
                        .padding(showsControls ? 10 : 0)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if asleep {
                ContentUnavailableView {
                    Label("Your Simular Box is asleep", systemImage: "moon.zzz")
                } description: {
                    Text("It wakes when the agent starts working, and its screen shows here.")
                } actions: {
                    if showsControls {
                        Button(waking ? "Waking…" : "Wake it") { wake() }.disabled(waking)
                    }
                }
            } else if let failure {
                ContentUnavailableView {
                    Label("Can't show your Simular Box", systemImage: "cloud")
                } description: {
                    Text(failure).lineLimit(showsControls ? nil : 3)
                } actions: {
                    if showsControls, config.boxEndpoint == nil {
                        Link("Open box.simular.ai", destination: Box.portal)
                    }
                }
            } else if hasKey {
                ProgressView("Opening your Simular Box…")
            } else {
                ContentUnavailableView("No Simular Box key", systemImage: "cloud",
                                       description: Text("Add your Simular Box key in the chat to see the box here."))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(showsControls ? 16 : 0)
        .task(id: Poll(attempt: attempt, isRunning: isRunning, hasKey: hasKey, takesOver: takesOver)) { await watch() }
        .onChange(of: controlling) { _, controlling in
            if !controlling { resetInputs() }
        }
        .onChange(of: screenReady, initial: true) { _, ready in
            if !showsControls { onScreenAvailability(ready) }
        }
        .onDisappear {
            resetInputs()
            if !showsControls { onScreenAvailability(false) }
        }
    }

    private func resetInputs() {
        inputGeneration = UUID()
        inputs?.cancel()
        inputs = nil
        queuedInputs.removeAll()
    }

    /// Send inputs in order. Releasing control discards any that have not been sent.
    private func send(_ action: [String: Any]) {
        guard canSendInput else { return }
        queuedInputs.append(QueuedInput(action: action, controlID: groupControlID))
        guard inputs == nil else { return }
        let generation = inputGeneration
        inputs = Task {
            defer {
                if inputGeneration == generation {
                    inputs = nil
                    queuedInputs.removeAll()
                }
            }
            while inputGeneration == generation, !Task.isCancelled, canSendInput, !queuedInputs.isEmpty {
                let input = queuedInputs.removeFirst()
                guard input.controlID == groupControlID else { continue }
                do {
                    let data: Data?
                    if let roomID = groupRoomID {
                        guard let controlID = input.controlID else { continue }
                        // Keep the RPC alive through local release. The model waits for it before
                        // returning the desktop to agents.
                        let operation = Task { @MainActor in
                            try await model.sendGroupBoxInput(input.action, to: computerID, in: roomID, controlID: controlID)
                        }
                        data = try await operation.value
                    } else {
                        data = try await BoxAccount.act(input.action, box: box, endpoint: endpoint)
                    }
                    guard inputGeneration == generation, !Task.isCancelled, canSendInput,
                          input.controlID == groupControlID else { return }
                    if let data, let next = NSImage(data: data) { image = next }
                } catch {
                    guard inputGeneration == generation, !Task.isCancelled, canSendInput,
                          input.controlID == groupControlID else { return }
                    failure = error.localizedDescription
                }
            }
        }
    }

    private func wake() {
        guard showsControls else { return }
        waking = true
        Task {
            defer { waking = false }
            do {
                try await BoxAccount.wake(box: box, endpoint: endpoint)
                attempt += 1
            } catch {
                failure = error.localizedDescription
                asleep = false
            }
        }
    }

    /// While the agent works, refreshes the screen every second. Otherwise shows the last frame
    /// and checks only every 30 s, so watching never keeps an idle box awake or wakes a sleeping one.
    private func watch() async {
        guard hasKey else {
            image = nil
            viewURL = nil
            asleep = false
            failure = nil
            return
        }
        failure = nil
        if showsControls, viewURL == nil {
            let url = try? await BoxAccount.viewURL(box: box, endpoint: endpoint)
            guard !Task.isCancelled else { return }
            viewURL = url
        }
        while !Task.isCancelled {
            do {
                if isRunning || image == nil || requestsControl || (!showsControls && (asleep || failure != nil)) {
                    let awake = try await BoxAccount.isRunning(box: box, endpoint: endpoint)
                    try Task.checkCancellation()
                    if awake {
                        asleep = false
                        repeat {
                            let data = try await BoxAccount.screenshot(box: box, endpoint: endpoint)
                            try Task.checkCancellation()
                            if let data, let next = NSImage(data: data) {
                                image = next
                                failure = nil
                            } else if !showsControls {
                                failure = "Box didn’t return its screen."
                            }
                            try await Task.sleep(for: .seconds(1))
                        } while (isRunning || requestsControl) && !Task.isCancelled
                    } else {
                        asleep = true
                    }
                }
                // Idle: wake up often enough to notice the agent starting.
                for _ in 0..<(image == nil ? 10 : 30) where !isRunning && !requestsControl {
                    try await Task.sleep(for: .seconds(1))
                }
                if !isRunning, image != nil {
                    let awake = try await BoxAccount.isRunning(box: box, endpoint: endpoint)
                    try Task.checkCancellation()
                    asleep = !awake
                }
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                if image == nil || !showsControls { failure = error.localizedDescription }
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }
}

/// The box's latest screenshot. While `control` is on, clicks, scrolling and keys over it become
/// box inputs (computer_act) at the matching point of the screenshot.
private struct BoxScreen: NSViewRepresentable {
    let image: NSImage
    let control: Bool
    let send: ([String: Any]) -> Void

    func makeNSView(context: Context) -> ScreenView { ScreenView() }

    func updateNSView(_ view: ScreenView, context: Context) {
        view.image = image
        view.send = send
        view.setControl(control)
        view.needsDisplay = true
        if control, view.window?.firstResponder !== view { view.window?.makeFirstResponder(view) }
    }

    static func dismantleNSView(_ view: ScreenView, coordinator: ()) {
        view.setControl(false)
    }

    final class ScreenView: NSView {
        var image: NSImage?
        private var control = false
        var send: ([String: Any]) -> Void = { _ in }
        /// Characters typed in a row, sent together.
        private var typed = ""
        private var flush: DispatchWorkItem?

        override var acceptsFirstResponder: Bool { control }
        override var isFlipped: Bool { true }

        func setControl(_ enabled: Bool) {
            guard control != enabled else { return }
            control = enabled
            guard !enabled else { return }
            flush?.cancel()
            flush = nil
            typed = ""
            scrollSum = 0
            if let window, window.firstResponder === self { window.makeFirstResponder(nil) }
        }

        override func draw(_ dirtyRect: NSRect) {
            // The view is flipped (clicks map from the top left); draw the image upright anyway.
            image?.draw(in: bounds, from: .zero, operation: .copy, fraction: 1, respectFlipped: true, hints: nil)
        }

        /// The point in screenshot pixels (the image is drawn to fill the view).
        private func pixel(_ event: NSEvent) -> (Double, Double)? {
            guard let image, bounds.width > 0, bounds.height > 0 else { return nil }
            let point = convert(event.locationInWindow, from: nil)
            let size = image.representations.first.map { NSSize(width: $0.pixelsWide, height: $0.pixelsHigh) } ?? image.size
            return ((point.x / bounds.width * size.width).rounded(), (point.y / bounds.height * size.height).rounded())
        }

        override func mouseDown(with event: NSEvent) {
            guard control else { return }
            window?.makeFirstResponder(self)
            guard let (x, y) = pixel(event) else { return }
            sendTyped()
            let action = event.clickCount >= 3 ? "triple_click" : event.clickCount == 2 ? "double_click" : "click"
            send(["action": action, "x": x, "y": y])
        }

        override func rightMouseDown(with event: NSEvent) {
            guard control, let (x, y) = pixel(event) else { return }
            sendTyped()
            send(["action": "right_click", "x": x, "y": y])
        }

        private var scrollSum: CGFloat = 0
        override func scrollWheel(with event: NSEvent) {
            guard control, let (x, y) = pixel(event) else { return }
            scrollSum += event.scrollingDeltaY
            // One box scroll step per notch-sized movement.
            let step: CGFloat = event.hasPreciseScrollingDeltas ? 40 : 1
            guard abs(scrollSum) >= step else { return }
            let amount = Int(abs(scrollSum) / step)
            let direction = scrollSum > 0 ? "up" : "down"
            scrollSum = 0
            send(["action": "scroll", "x": x, "y": y, "direction": direction, "amount": min(amount, 10)])
        }

        override func keyDown(with event: NSEvent) {
            guard control else { return super.keyDown(with: event) }
            let flags = event.modifierFlags.intersection([.command, .control, .option])
            if let name = Self.keyNames[event.keyCode] {
                sendTyped()
                if flags.isEmpty { send(["action": "key", "key": name]) }
                else { send(["action": "hotkey", "keys": Self.modifiers(flags) + [name]]) }
                return
            }
            if !flags.isEmpty, let character = event.charactersIgnoringModifiers?.lowercased(), !character.isEmpty {
                sendTyped()
                send(["action": "hotkey", "keys": Self.modifiers(flags) + [character]])
                return
            }
            guard let characters = event.characters, !characters.isEmpty else { return }
            typed += characters
            flush?.cancel()
            let work = DispatchWorkItem { [weak self] in self?.sendTyped() }
            flush = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: work)
        }

        private func sendTyped() {
            flush?.cancel()
            guard control, !typed.isEmpty else { return }
            send(["action": "type", "text": typed])
            typed = ""
        }

        /// The Mac's ⌘ is the box's Ctrl (copy, paste, select all…); ⌥ is Alt.
        private static func modifiers(_ flags: NSEvent.ModifierFlags) -> [String] {
            var keys: [String] = []
            if flags.contains(.command) || flags.contains(.control) { keys.append("ctrl") }
            if flags.contains(.option) { keys.append("alt") }
            return keys
        }

        private static let keyNames: [UInt16: String] = [
            36: "return", 76: "return", 48: "tab", 53: "escape", 51: "BackSpace", 117: "Delete",
            123: "Left", 124: "Right", 125: "Down", 126: "Up",
            115: "Home", 119: "End", 116: "Page_Up", 121: "Page_Down",
        ]
    }
}
