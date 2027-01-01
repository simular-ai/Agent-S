import Foundation

/// The command that runs one DeepSeek Harness (`dsh`) turn inside the guest: headless, JSON
/// events, the model reached through the turn's tunnel (Ollama or the matching model proxy).
/// Its patch sets the instructions and model and keeps everything else local: no session-log upload to DeepSeek, no
/// telemetry, no DeepSeek web search. Its shell runs unconfined (the computer is the sandbox),
/// which also drops the sandbox-escalation arguments small models confuse with the required ones.
public struct DeepSeekCommand: Equatable, Sendable {
    public var prompt: String
    public var resume: String?
    public var model: String
    public var provider: ModelProvider
    public var apiKey: String
    private let guestPort: UInt16
    private let allowsSteering: Bool
    private let modelLimits: ModelTokenLimits?
    private let acceptsImages: Bool
    private let guestImages: [DeepSeekGuestImage]
    private let agentID: UUID?

    /// Pinned: dsh is a developer preview with breaking changes between releases.
    public static let version = "0.2.2-rc.5"
    static let patchPath = "/home/sai/.dsh/agent-s.patch.yml"

    public init(prompt: String, resume: String?, model: String, provider: ModelProvider = .ollama,
                apiKey: String? = nil, guestPort: UInt16 = 11434, allowsSteering: Bool = false,
                modelLimits: ModelTokenLimits? = nil, acceptsImages: Bool = false,
                guestImages: [DeepSeekGuestImage] = [], agentID: UUID? = nil) {
        self.prompt = prompt
        self.resume = resume
        self.model = model
        self.provider = provider
        self.apiKey = apiKey ?? provider.placeholderKey
        self.guestPort = guestPort
        self.allowsSteering = allowsSteering
        self.modelLimits = modelLimits
        self.acceptsImages = acceptsImages
        self.guestImages = acceptsImages ? guestImages : []
        self.agentID = agentID
    }

    /// The overlay applied on top of dsh's headless profile.
    public var patch: String {
        let id: String
        if provider.usesOpenAICompatibleProxy {
            // A JSON string is a YAML double-quoted scalar. Keep the endpoint's exact ID
            // without letting it introduce another field or a dsh JavaScript tag.
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.withoutEscapingSlashes]
            id = String(decoding: try! encoder.encode(model), as: UTF8.self)
        } else {
            let allowed = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:/@-")
            id = "\"\(String(model.filter { allowed.contains($0) }))\""
        }
        let limits = ModelTokenLimits.resolve(modelLimits, for: provider)
        let hasLimits = provider.usesOpenAICompatibleProxy || modelLimits?.isEmpty == false
        let limitSettings = hasLimits
            ? "\n            contextWindow: \(limits.contextTokens)\n            maxTokens: \(limits.outputTokens)" : ""
        let imageSettings = acceptsImages ? "\n            input: [text, image]" : ""
        let headroom = DeepSeekSDKProfile.compactionHeadroom(contextTokens: limits.contextTokens, outputTokens: limits.outputTokens)
        let compactionSettings = hasLimits
            ? "\n- id: compaction-basic\n  config:\n    headroomTokens: \(headroom)\n    maxTokens: \(max(1, headroom))" : ""
        let instructions = AgentInstructions.text(for: .deepSeek)
            .components(separatedBy: "\n").joined(separator: "\n      ")
        return """
        - id: system-prompt
          config:
            personaPrefix: |-
              \(instructions)
        - id: llm-pi-ai
          config:
            providers:
              saige:
                apiKeyEnv: AGENT_S_PROXY_KEY
                api: openai-completions
                baseURL: http://127.0.0.1:\(guestPort)/v1
                models:
                  - id: \(id)\(limitSettings)\(imageSettings)
        - id: agent-default-model
          config:
            provider: saige
            model: \(id)\(compactionSettings)
        - id: session-log-deepseek
          disabled: true
        - id: session-telemetry-otel
          disabled: true
        - id: web-search-deepseek
          disabled: true
        - id: bash-sandbox
          disabled: true
        - id: permission
          disabled: true
        - insert:
            - id: agent-s-live-text
              name: ./\(DeepSeekStreamingPlugin.filename)
            - id: bash-local
              name: "@deepseek-ai/dsh-bash-local"
        """
    }

    public var remoteShell: String {
        let patchPath = agentID.map { "/home/sai/.dsh/agent-s-\($0.uuidString.lowercased()).patch.yml" }
            ?? (provider == .ollama ? Self.patchPath : "/home/sai/.dsh/agent-s-\(provider.rawValue).patch.yml")
        var dsh = ["dsh", "--profile", "headless", "--patch", patchPath, "--json"]
        if let resume { dsh += ["--session-id", quote(resume)] }
        dsh.append(quote(prompt))
        let images = guestImages.isEmpty ? ""
            : "AGENT_S_DSH_PROMPT_IMAGES=\(quote(String(decoding: try! JSONEncoder().encode(guestImages), as: UTF8.self))) "
        return "mkdir -p ~/work ~/.dsh && cd ~/work"
            + " && printf '%s\\n' \(quote(patch)) > \(patchPath)"
            + " && DISPLAY=:0 DSH_TELEMETRY_MODE=DISABLED AGENT_S_PROXY_KEY=\(quote(apiKey)) "
            + images
            + (allowsSteering ? "AGENT_S_STEERING=1 " : "")
            + dsh.joined(separator: " ") + (allowsSteering ? "" : " </dev/null")
    }

    public func quote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}

/// The Box profile runs the pinned SDK runtime with only the remote Box bridge rather than the
/// SDK's local filesystem, shell, or working-directory tools.
public enum DeepSeekBoxProfile {
    public static let patch = patch(acceptsImages: false)

    public static func patch(acceptsImages: Bool) -> String {
        DeepSeekSDKProfile.patch(server: "box", environmentPrefix: "AGENT_S_BOX", acceptsImages: acceptsImages)
    }
}

/// The Mac profile uses the same restricted runtime with the app's approval-gated Mac bridge.
public enum DeepSeekMacProfile {
    public static let patch = patch(acceptsImages: false)

    public static func patch(acceptsImages: Bool) -> String {
        DeepSeekSDKProfile.patch(server: "agent_s", environmentPrefix: "AGENT_S_MAC",
                                 toolCallTimeoutMs: 1_800_000, acceptsImages: acceptsImages)
    }
}

/// DeepSeek Harness's SDK runtime: one long-lived `dsh --profile sdk-minimal` process per agent,
/// driven over newline-delimited JSON-RPC on stdio. Every turn is a `session/prompt` on it.
public enum DeepSeekSDKProfile {
    /// The model route the patch registers. `initialize` selects it with the agent's model.
    public static let provider = "agent-s"

    /// Keep DeepSeek's compaction buffer proportional to the available input window.
    /// The harness defaults to 65,536 tokens, which can exhaust a small model's window.
    public static func compactionHeadroom(contextTokens: Int, outputTokens: Int) -> Int {
        guard outputTokens >= 0, contextTokens > outputTokens else { return 0 }
        return min(65_536, (contextTokens - outputTokens - 1) / 8)
    }

    public static func arguments(entry: String?, patchPath: String) -> [String] {
        (entry.map { [$0] } ?? []) + ["--profile", "sdk-minimal", "--patch", patchPath]
    }

    /// A new client-chosen session identity in the form dsh's persistence uses.
    public static func newSessionID() -> String { "session-" + UUID().uuidString.lowercased() }

    /// Whether `id` is a session identity this app created or dsh reported.
    public static func isSessionID(_ id: String) -> Bool {
        id.hasPrefix("session-") && UUID(uuidString: String(id.dropFirst("session-".count))) != nil
    }

    static func patch(server: String, environmentPrefix: String, toolCallTimeoutMs: Int? = nil,
                      acceptsImages: Bool = false) -> String {
        let timeout = toolCallTimeoutMs.map { "\n        toolCallTimeoutMs: \($0)" } ?? ""
        let imageSettings = acceptsImages ? "\n                input: [text, image]" : ""
        let attachmentStorage = acceptsImages
            ? "\n- id: attachment-local\n  config:\n    dshHome: !!js process.env.AGENT_S_DSH_ATTACHMENT_HOME ?? process.env.DSH_HOME" : ""
        return """
        - id: llm-deepseek
          disabled: true
        - id: session-log-deepseek
          disabled: true
        - id: plugin-package-inventory-deepseek
          disabled: true
        - id: deepseek-llm-api-extensions
          disabled: true
        - id: tool-fs
          disabled: true
        - id: tool-working-directory
          disabled: true
        - id: persistent-bash
          disabled: true
        - id: persistent-pwsh
          disabled: true
        - id: terminal-bash
          disabled: true
        - id: terminal-pwsh
          disabled: true
        - id: pty
          disabled: true
        - id: subprocess
          disabled: true
        - id: mcp-resources
          disabled: true
        - id: sessions
          config:
            root: !!js process.env.AGENT_S_DSH_SESSIONS
            compression: none\(attachmentStorage)
        - id: compaction-basic
          config:
            headroomTokens: !!js Number(process.env.AGENT_S_DSH_HEADROOM ?? 65536)
            maxTokens: !!js Math.max(1, Number(process.env.AGENT_S_DSH_HEADROOM ?? 65536))
        - insert:
            - id: agent-s-live-text
              name: ./\(DeepSeekStreamingPlugin.filename)
            - id: llm-pi-ai
              name: '@deepseek-ai/dsh-llm-pi-ai'
              config:
                providers:
                  \(provider):
                    api: openai-completions
                    apiKeyEnv: AGENT_S_MODEL_TOKEN
                    baseURL: !!js process.env.AGENT_S_MODEL_URL
                    models:
                      - id: !!js process.env.AGENT_S_MODEL
                        contextWindow: !!js Number(process.env.AGENT_S_MODEL_CONTEXT)
                        maxTokens: !!js Number(process.env.AGENT_S_MODEL_OUTPUT)\(imageSettings)
            - id: mcp-\(server)
              name: '@deepseek-ai/dsh-mcp-client'
              config:
                serverName: \(server)
                transport: streamable-http
                url: !!js process.env.\(environmentPrefix)_URL
                headers:
                  Authorization: !!js process.env.\(environmentPrefix)_AUTHORIZATION
                startupTimeoutMs: 10000\(timeout)
                reconnect:
                  enabled: false
                failOnStartupError: true
        """
    }
}

/// Parses one DeepSeek Harness process's output and reconciles live text with committed messages.
public struct DeepSeekStream {
    public static let outputLimitMessage = "The model reached its output limit. Ask it to continue in this chat."

    private var liveAttempt: String?

    public init() {}

    public static func parse(line: String) -> [ClaudeEvent] {
        var stream = Self()
        return stream.consume(line: line)
    }

    public mutating func consume(line: String) -> [ClaudeEvent] {
        guard let data = line.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return [] }
        return consume(object: object)
    }

    /// One event in the headless line format, from either harness mode.
    public mutating func consume(object: [String: Any]) -> [ClaudeEvent] {
        guard let type = object["type"] as? String else { return [] }
        switch type {
        case "agent_s_steer_ready":
            return [.steeringReady]
        case "agent_s_steer_result":
            guard let id = object["id"] as? String, !id.isEmpty,
                  let accepted = object["accepted"] as? Bool else { return [] }
            return [.steeringResult(id: id, accepted: accepted)]
        case "agent_s_text_stream":
            guard let id = object["id"] as? String, !id.isEmpty else { return [] }
            liveAttempt = id
            return []
        case "agent_s_text_delta", "agent_s_text_snapshot":
            guard let id = object["id"] as? String, id == liveAttempt,
                  let text = object["text"] as? String else { return [] }
            if type == "agent_s_text_snapshot" {
                liveAttempt = nil
                return [.textSnapshot(id: id, text: text)]
            }
            return text.isEmpty ? [] : [.textDelta(id: id, text: text)]
        case "session":
            guard let id = object["sessionId"] as? String else { return [] }
            return [.started(sessionId: id, model: nil)]
        case "tool_call":
            let input = object["input"] as? [String: Any] ?? [:]
            let tool = object["tool"] as? String ?? "tool"
            let summary = (input["command"] as? String).map { ClaudeStream.summarize(tool: tool, input: ["command": $0]) }
                ?? ClaudeStream.summarize(tool: tool, input: input)
            let description = (input["description"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let actionDescription = description.flatMap { text -> String? in
                guard !text.isEmpty, text.utf8.count <= 120, !text.contains(where: \.isNewline),
                      !text.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
                return text
            }
            return [.toolCall(id: object["callId"] as? String ?? "", name: tool, summary: summary,
                              detail: ToolActivity.detail(input: input), description: actionDescription)]
        case "tool_result":
            let result = object["result"].map { $0 as? String ?? String(describing: $0) } ?? ""
            return [.toolResult(id: object["callId"] as? String ?? "", output: ClaudeStream.clip(result),
                                isError: (object["status"] as? String) != "completed")]
        case "text":
            // The bundled plugin emits canonical snapshots of these same committed messages.
            guard liveAttempt == nil, let text = object["text"] as? String,
                  !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
            return [.text(text)]
        case "status":
            guard object["phase"] as? String == "step_end",
                  let usage = object["usage"] as? [String: Any] else { return [] }
            let input = ((usage["inputTokens"] as? Int) ?? 0) + ((usage["cacheReadTokens"] as? Int) ?? 0)
            let output = (usage["outputTokens"] as? Int) ?? 0
            return input + output > 0 ? [.usage(input: input, output: output)] : []
        case "final":
            // The answer already arrived as text events; this only says how the turn ended.
            let kind = (object["reason"] as? [String: Any])?["kind"] as? String
            if kind == "max-tokens" {
                return [.finished(result: Self.outputLimitMessage, isError: true, costUSD: nil)]
            }
            return [.finished(result: kind == "completed" ? nil : "DeepSeek Harness stopped: \(kind ?? "unknown")",
                              isError: kind != "completed", costUSD: nil)]
        default:
            return []
        }
    }
}
