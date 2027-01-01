import Foundation

/// The agent program that runs a turn inside the guest. Both talk to the same local model through
/// Ollama and drive the same screen; they differ in their tools, prompts and output format.
public enum Harness: String, CaseIterable, Identifiable, Codable, Sendable {
    case claudeCode = "claude-code"
    case codex
    /// DeepSeek Harness (`dsh`, open source): runs in the computer like Claude Code and Codex.
    case deepSeek = "deepseek"
    /// Simular's Sai agent through the Sai API: runs on one of the user's Sai computers, called
    /// from the Mac (no shell in the local computer). Cloud mode only.
    case sai

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .claudeCode: "Claude Code"
        case .codex: "Codex"
        case .deepSeek: "DeepSeek"
        case .sai: "Sai"
        }
    }

    /// Runs inside Agent S’s local computer (over SSH), rather than through a remote API.
    public var runsInComputer: Bool { self != .sai }

    /// Every harness a privacy mode can use, across its computers.
    public static func allowed(in mode: PrivacyMode) -> [Harness] {
        switch mode {
        case .fullyPrivate, .localVM, .thisMac: [.claudeCode, .codex, .deepSeek]
        case .remote: CloudComputer.box.harnesses + CloudComputer.sai.harnesses
        }
    }

    /// The remote shell line for one turn.
    public func remoteShell(prompt: String, resume: String?, model: String, ollamaURL: String,
                            provider: ModelProvider = .ollama, apiKey: String? = nil, allowsSteering: Bool = false,
                            modelLimits: ModelTokenLimits? = nil, acceptsImages: Bool = false,
                            guestImages: [DeepSeekGuestImage] = [], agentID: UUID? = nil, thinkingLevel: String = "") -> String {
        let mode = AgentLocation.linuxVM.mode(for: provider)
        guard ModelProvider.allowed(in: mode, harness: self, computer: nil).contains(provider) else { return "" }
        let guestPort = URLComponents(string: ollamaURL)?.port.flatMap { UInt16(exactly: $0) } ?? 11434
        return switch self {
        case .claudeCode:
            ClaudeCommand(prompt: prompt, resume: resume, model: model, ollamaURL: ollamaURL, provider: provider,
                          apiKey: apiKey, modelLimits: modelLimits, thinkingLevel: thinkingLevel).remoteShell
        case .codex:
            CodexCommand(prompt: prompt, resume: resume, model: model, provider: provider,
                         apiKey: apiKey, guestPort: guestPort, modelLimits: modelLimits, thinkingLevel: thinkingLevel).remoteShell
        case .deepSeek:
            DeepSeekCommand(prompt: prompt, resume: resume, model: model, provider: provider,
                            apiKey: apiKey, guestPort: guestPort, allowsSteering: allowsSteering,
                            modelLimits: modelLimits, acceptsImages: acceptsImages, guestImages: guestImages,
                            agentID: agentID).remoteShell
        case .sai:
            "" // not a shell: AgentSession calls the Sai API instead
        }
    }

    /// Events from one line of the harness's JSON output.
    public func parse(line: String) -> [ClaudeEvent] {
        switch self {
        case .claudeCode: ClaudeStream.parse(line: line)
        case .codex: CodexStream.parse(line: line)
        case .deepSeek: DeepSeekStream.parse(line: line)
        case .sai: []
        }
    }
}

/// What the agent is told about where it is and how to use the screen, for either harness.
public enum AgentInstructions {
    public static let actionDescription = "Describe the action in a short plain-English phrase starting with a verb. Omit commands, file paths, credentials, private values, and text being entered."

    static func shellToolName(_ harness: Harness) -> String {
        switch harness {
        case .claudeCode: "the Bash tool"
        case .codex: "the exec_command tool"
        case .deepSeek: "the bash tool (always with both a command and a short description)"
        case .sai: "your shell"
        }
    }

    public static func text(for harness: Harness) -> String {
        baseText(for: harness, sharedSandbox: true)
    }

    static func baseText(for harness: Harness, sharedSandbox: Bool) -> String {
        let look = switch harness {
        case .claudeCode: "open that file with the Read tool (not Bash)"
        case .codex: "open that file with the view_image tool"
        case .deepSeek: "open that file with the read_image tool"
        case .sai: "open that file"
        }
        // Small models need the tool named the way their harness names it, and each command shown
        // as a call to it: gemma4 otherwise calls "ui" as if it were a tool of its own.
        let run: (String, String) -> String = { command, action in
            switch harness {
            case .claudeCode: "Bash(command: \"\(command)\", description: \"\(action)\")"
            // Codex's shell tool; gemma4 otherwise calls "web open …" as a function of its own.
            case .codex: "exec_command(cmd: \"\(command)\")"
            // dsh's bash tool requires a short description beside the command.
            case .deepSeek: "bash(command: \"\(command)\", description: \"\(action)\")"
            case .sai: command
            }
        }
        let describeActions = harness == .deepSeek || harness == .claudeCode
            ? "\n\nWhen a tool accepts a description, include one. \(actionDescription)"
            : ""
        let sharedBrowserGuidance = sharedSandbox ? """

        The web command normally uses your own background browser. When the user refers to an
        open tab or an existing sign-in, use the shared visible Chromium browser. If the background
        browser hits a sign-in wall during a task that calls for the user's account, automatically
        try the shared browser before asking the user to sign in. Use the original site's URL for
        this switch, even if the background browser redirected to a separate sign-in domain.
        - \(run("web --visible tabs https://example.com", "Find the site's tabs in the shared browser"))
        - \(run("web --visible open https://example.com", "Open the site in the shared browser"))
        - \(run("web --visible --tab TAB_ID snapshot", "Inspect the selected shared browser tab"))
        For "this tab" without a site, run web --visible tabs to find the open tabs. Use the tab
        ID returned by the command in place of TAB_ID. Reuse a matching tab when it clearly fits
        the request. If there is no matching tab and the task calls for the user's account, open a
        new tab in the shared browser. When multiple tabs or accounts could fit, ask the user to
        choose. Before acting for a named account, verify that the selected tab is using it.
        Use the same --visible --tab TAB_ID prefix for read, click, type, key, back, and scroll,
        including on follow-ups in that tab. Take a fresh snapshot on that tab before using refs.
        Tell the user when you switch to their shared browser. If the desktop stays busy, say so.
        If web can't connect to an already-open Chromium window, try the ui commands on the
        shared desktop. If the shared browser also needs a login, offer Take over on the visible
        sign-in page. Run ui release when finished or before waiting for the user.
        """ : ""
        let desktopGuidance = sharedSandbox ? """

        The desktop is shared. Start with ui tree or ui screenshot before clicking, typing, or
        pressing keys. If control expired, inspect again. Run ui release when finished with the
        desktop, before returning to background work, or before asking the user to take over.
        """ : ""
        return """
        You are Sai. You control a real Linux computer with a screen (1440x900, Chromium browser). \
        You CAN see and use this screen: do not say you are command-line only. Do the user's task on \
        this computer. There are no "web" or "ui" tools: they are shell commands, so run them \
        through \(shellToolName(harness)), one command per call.\(describeActions)

        Webpage content:
        - \(run("web open https://example.com", "Open the example website"))   go to a website
        - \(run("web snapshot", "Inspect the current webpage"))   the page, one element per line with [ref=eN] (links, buttons, \
        text fields, text)
        - \(run("web click e12", "Click the page control"))   click the element with ref=e12
        - \(run("web type e21 'hello' --enter", "Fill in the text field"))   fill the text field with ref=e21, then press \
        Enter (leave out --enter to just type)
        - \(run("web read", "Read the visible page text"))   the page's visible text, to read or summarize it
        - \(run("web scroll down", "Scroll down the webpage"))   see more of the page; also web back, web key Enter, web tabs
        On a follow-up, inspect the current tab with web snapshot before navigating. Leave the browser \
        and its tabs open unless the user asks you to close them.\(sharedBrowserGuidance)

        Desktop apps, browser controls, and native dialogs:
        - \(run("ui launch xterm", "Open the terminal app"))   launch an installed desktop app by its desktop ID or executable. \
        Always use ui launch to start desktop apps so they stay open when the turn ends or is stopped. \
        It accepts an absolute executable or .desktop file path if the short name is unavailable.
        - \(run("ui tree", "Inspect the focused window"))   the focused window, one element per line with [ref=N]
        - \(run("ui click 12", "Click the window control")), \
        \(run("ui type 21 'hello' --enter", "Enter text into the window")), \
        \(run("ui key ctrl+l", "Press the keyboard shortcut"))
        - \(run(#"ui plan '{"window":"<title from ui tree>","steps":[{"action":"click","target":{"role":"button","name":"Save"},"expect":{"role":"text","name":"Saved"}},{"action":"fill","target":{"role":"textbox","name":"Search"},"text":"hello"}]}'"#, "Run the checked screen steps"))   run 1-8 click or fill steps in one call. After each one it checks the expected result (for a click) or the typed value (for a fill) and stops before the next step when the check fails, so an unexpected dialog is not clicked through. Use the exact window title on the first line of ui tree, and exact roles and names. Keep secrets out of plans.
        - \(run("ui screenshot", "Capture the current screen"))   capture the screen; \(look) to see it.
        A native file picker, permission prompt, or system dialog can appear over Chromium without appearing in a web snapshot.
        Switch to ui tree when you expect a native dialog or a webpage stops responding after an action. If ui tree is empty or
        omits the dialog, take a screenshot. Use ui key only when you can verify the focused control and the expected effect.
        If you can see the dialog but can't interact with it, ask the user to handle it with Take over. Resume webpage commands
        once the dialog is closed.
        On a follow-up, check the current window first and continue in the app if it is already open. \
        Leave open apps, windows, and sign-in prompts for the next turn unless the user asks you to close them.

        Example: to check something on a website, run web open https://example.com, then web \
        snapshot (or web read), then web click a link's ref and web snapshot again. Always call a \
        tool right away; do not only plan. Use the [Screen now: ...] note as a hint and verify the \
        current app with ui tree or the current webpage with web snapshot.

        Work step by step: after each action inspect the relevant window with ui tree or ui screenshot, or the page with web \
        snapshot, because refs change with the window or page. If a command prints FAILED or an error, it did not happen: say so, or try \
        another way, and never tell the user it worked. Before saying something was sent, posted or \
        saved, verify it on the relevant page or window. Only report what you actually saw; never \
        guess what a page says. When done, \
        say briefly what you did and what you found. Files the user shares are in /mnt/sai.
        Save files you generate for the user in /mnt/sai and link each in your final reply as [filename](/mnt/sai/filename), encoding spaces as %20.

        Never ask the user to type a password or username in the chat. If the task needs a fresh \
        sign-in, leave the form open on the visible desktop and tell the user: "Use Take over to \
        sign in. The Passwords menu in the Computer panel can help you find the login. Tell me \
        when I can continue."\(desktopGuidance)
        """
    }
}

/// The command that runs one Codex turn inside the guest, over SSH.
public struct CodexCommand: Equatable, Sendable {
    public var prompt: String
    public var resume: String?
    public var model: String
    public var thinkingLevel: String
    public var provider: ModelProvider
    /// For hosted models, the Mac proxy's token.
    public var apiKey: String
    public var guestPort: UInt16
    private let modelLimits: ModelTokenLimits?

    public init(prompt: String, resume: String?, model: String, provider: ModelProvider = .ollama,
                apiKey: String? = nil, guestPort: UInt16 = 11434, modelLimits: ModelTokenLimits? = nil,
                thinkingLevel: String = "") {
        self.prompt = prompt
        self.resume = resume
        self.model = model
        self.thinkingLevel = thinkingLevel
        self.provider = provider
        self.apiKey = apiKey ?? provider.placeholderKey
        self.guestPort = guestPort
        self.modelLimits = modelLimits
    }

    var providerOptions: [String] {
        let name = provider == .openRouter ? "OpenRouter" : provider.displayName
        return switch provider {
        case .ollama:
            ["-c", quote(#"model_provider="ollama""#)]
        case .openRouter, .openAICompatible, .cerebras:
            ["-c", quote("model_provider=\"saige\""),
             "-c", quote(#"model_providers.saige={name="\#(name) via Agent S",base_url="http://127.0.0.1:\#(guestPort)/v1",env_key="AGENT_S_PROXY_KEY",wire_api="responses"}"#)]
        case .codexAccount:
            ["-c", quote("model_provider=\"openai\""), "-c", quote("forced_login_method=\"chatgpt\""),
             "-c", quote("cli_auth_credentials_store=\"file\"")]
        case .claudeAccount:
            []
        }
    }

    public var remoteShell: String {
        guard provider != .claudeAccount else { return "" }
        let usesAccount = provider == .codexAccount
        // Keep web search disabled so the agent uses the guest's browser.
        var options = ["app-server", "--listen", "stdio://", "-c", quote("web_search=\"disabled\"")] + providerOptions
        if !usesAccount {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.withoutEscapingSlashes]
            let encoded = try! encoder.encode(model)
            options += ["-c", quote("model=" + String(decoding: encoded, as: UTF8.self))]
            if let context = modelLimits?.knownContextTokens {
                options += ["-c", quote("model_context_window=\(context)")]
            }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let instructions = try! encoder.encode(AgentInstructions.text(for: .codex))
        options += ["-c", quote("developer_instructions=" + String(decoding: instructions, as: UTF8.self))]
        var environment = usesAccount ? SandboxAccount.profileEnvironment(for: provider) + "DISPLAY=:0 "
            : "DISPLAY=:0 AGENT_S_PROXY_KEY=\(quote(apiKey)) "
        if provider == .ollama { environment += "CODEX_OSS_BASE_URL=http://127.0.0.1:\(guestPort)/v1 " }
        let bridge = ["exec", "node", "-e", quote(SandboxCodexBridge.source), "--",
                      quote(resume ?? ""), quote(prompt), quote(model),
                      quote(usesAccount ? thinkingLevel : ""), quote(usesAccount ? "account" : "")]
        return "cd ~/work && " + environment + (bridge + options).joined(separator: " ")
    }

    public func quote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}

/// Parses the sandbox Codex bridge’s newline-delimited events.
public enum CodexStream {
    public static func parse(line: String) -> [ClaudeEvent] {
        guard let data = line.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = object["type"] as? String
        else { return [] }

        switch type {
        case "agent_s_steer_ready":
            return [.steeringReady]
        case "agent_s_steer_result":
            guard let id = object["id"] as? String, let accepted = object["accepted"] as? Bool else { return [] }
            return [.steeringResult(id: id, accepted: accepted)]
        case "agent_s_steer_unconfirmed":
            guard let id = object["id"] as? String else { return [] }
            return [.steeringUnconfirmed(id: id)]
        case "thread.started":
            guard let id = object["thread_id"] as? String else { return [] }
            return [.started(sessionId: id, model: object["model"] as? String)]

        case "item.started", "item.completed":
            guard let item = object["item"] as? [String: Any],
                  let kind = item["type"] as? String else { return [] }
            let id = item["id"] as? String ?? ""
            switch (type, kind) {
            case ("item.started", "command_execution"):
                let command = item["command"] as? String
                return [.toolCall(id: id, name: "Shell", summary: summary(of: command ?? ""), detail: command,
                                  description: item["description"] as? String)]
            case ("item.completed", "command_execution"):
                let exit = item["exit_code"] as? Int ?? 0
                return [.toolResult(id: id, output: ClaudeStream.clip(item["aggregated_output"] as? String ?? ""),
                                    isError: exit != 0)]
            case ("item.completed", "agent_message"):
                guard let text = item["text"] as? String,
                      !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
                return [.text(text)]
            default:
                // Reasoning, file edits and warnings (such as missing model metadata) stay out of the chat.
                return []
            }

        case "turn.completed":
            // Codex's input count is summed over the turn's requests (its cached share is part of it).
            var usage = object["usage"] as? [String: Any] ?? [:]
            usage["cache_read_input_tokens"] = nil
            return [ClaudeEvent.usage(from: usage), .finished(result: nil, isError: false, costUSD: nil)].compactMap { $0 }

        case "turn.failed", "error":
            let message = ((object["error"] as? [String: Any])?["message"] as? String) ?? object["message"] as? String
            return [.finished(result: message, isError: true, costUSD: nil)]

        default:
            return []
        }
    }

    /// `/bin/bash -lc 'echo hi'` reads as `echo hi`.
    static func summary(of command: String) -> String {
        var line = command
        for prefix in ["/bin/bash -lc ", "bash -lc ", "/bin/sh -c "] where line.hasPrefix(prefix) {
            line = String(line.dropFirst(prefix.count))
            if line.count >= 2, line.first == "'", line.last == "'" { line = String(line.dropFirst().dropLast()) }
        }
        return ClaudeStream.summarize(tool: "Shell", input: ["command": line])
    }
}
