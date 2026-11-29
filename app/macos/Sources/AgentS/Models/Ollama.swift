import Foundation
import AgentSCore

/// The host's Ollama: whether it is up, which models it has, pulling the ones the app needs.
struct Ollama {
    static let base = URL(string: "http://127.0.0.1:11434")!
    static let port: UInt16 = 11434
    static let nemotronNano4B = "nemotron-3-nano:4b"
    static let nemotronBoltE4B = "nemotron-3.5-bolt:e4b"

    struct Model: Identifiable, Hashable {
        let name: String
        let size: Int64
        let digest: String?
        let usesRemoteInference: Bool
        let remoteHost: String?
        var id: String { name }

        func matches(_ model: String) -> Bool {
            Ollama.normalizedName(name) == Ollama.normalizedName(model)
        }
    }

    enum Billing {
        case local, cloud, unknown

        var label: String {
            switch self {
            case .local: "Local · No API charge"
            case .cloud: "Ollama Cloud billing"
            case .unknown: "Pricing unavailable"
            }
        }
    }

    static let cloudPricingURL = URL(string: "https://ollama.com/pricing")!

    static func billing(for name: String, installed: Model?) -> Billing {
        if let host = installed?.remoteHost {
            return URL(string: host)?.host?.lowercased() == "ollama.com" ? .cloud : .unknown
        }
        if isCloudReference(name) { return .cloud }
        if installed?.usesRemoteInference == true { return .unknown }
        switch normalizedName(name) {
        case nemotronNano4B, nemotronBoltE4B, "gemma4": return .local
        default: return installed == nil ? .unknown : .local
        }
    }

    static func displayName(for name: String) -> String {
        switch Ollama.normalizedName(name) {
        case "gemma4": "Gemma 4"
        case Ollama.nemotronBoltE4B: "Nemotron 3.5 Bolt E4B"
        case Ollama.nemotronNano4B: "Nemotron 3 Nano 4B"
        default: name
        }
    }

    static func suggestedModelInput(for name: String) -> ModelInputCapability? {
        switch normalizedName(name) {
        case nemotronNano4B: .textOnly
        case nemotronBoltE4B, "gemma4": .multimodal
        default: nil
        }
    }

    static func normalizedName(_ model: String) -> String {
        model.hasSuffix(":latest") ? String(model.dropLast(7)) : model
    }

    static func isCloudReference(_ model: String) -> Bool {
        guard let colon = model.lastIndex(of: ":") else { return false }
        let tag = model[model.index(after: colon)...].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !tag.contains("/") && (tag == "cloud" || tag.hasSuffix("-cloud"))
    }

    /// Ollama's version, or nil when it is not running (or older than its Anthropic endpoint).
    static func version(timeout: TimeInterval = 10) async -> String? {
        var request = URLRequest(url: base.appendingPathComponent("api/version"))
        request.timeoutInterval = timeout
        guard let (data, _) = try? await URLSession.shared.data(for: request),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return json["version"] as? String
    }

    static func models(timeout: TimeInterval = 60) async -> [Model] {
        var request = URLRequest(url: base.appendingPathComponent("api/tags"))
        request.timeoutInterval = timeout
        request.cachePolicy = .reloadIgnoringLocalCacheData
        guard let (data, _) = try? await URLSession.shared.data(for: request) else { return [] }
        return parseModels(data)
    }

    static func parseModels(_ data: Data) -> [Model] {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = json["models"] as? [[String: Any]] else { return [] }
        return list.compactMap { item in
            guard let name = item["name"] as? String else { return nil }
            let remoteHost = (item["remote_host"] as? String).flatMap { $0.isEmpty ? nil : $0 }
            let isRemote = remoteHost != nil || (item["remote_model"] as? String)?.isEmpty == false
            return Model(name: name, size: (item["size"] as? NSNumber)?.int64Value ?? 0,
                         digest: item["digest"] as? String, usesRemoteInference: isRemote, remoteHost: remoteHost)
        }
    }

    /// Installed variants can have different capabilities from the public model with the same name.
    static func inputCapability(for name: String) async -> ModelInputCapability? {
        guard let capabilities = await completionCapabilities(for: name) else { return nil }
        return capabilities.contains("vision") || capabilities.contains("audio") ? .multimodal : .textOnly
    }

    static func acceptsImages(for name: String) async -> Bool {
        await completionCapabilities(for: name)?.contains("vision") == true
    }

    private static func completionCapabilities(for name: String) async -> [String]? {
        var request = URLRequest(url: base.appendingPathComponent("api/show"))
        request.httpMethod = "POST"
        request.timeoutInterval = 5
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONEncoder().encode(["model": name])
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let capabilities = json["capabilities"] as? [String],
              capabilities.contains("completion") else { return nil }
        return capabilities
    }

    /// Pulls a model, reporting Ollama's status and the fraction of reported bytes downloaded.
    static func pull(_ name: String, update: @escaping @MainActor (String, Double?) -> Void) async throws {
        var request = URLRequest(url: base.appendingPathComponent("api/pull"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["model": name, "stream": true])
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let response = response as? HTTPURLResponse else { throw PullFailure.incomplete }
        guard (200..<300).contains(response.statusCode) else { throw PullFailure.httpStatus(response.statusCode) }
        var progress = PullProgress()
        for try await line in bytes.lines {
            guard let data = line.data(using: .utf8),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
            if let error = json["error"] as? String { throw PullFailure.server(error) }
            guard let status = json["status"] as? String else { continue }
            let total = (json["total"] as? NSNumber)?.doubleValue
            let completed = (json["completed"] as? NSNumber)?.doubleValue
            let fraction = progress.update(status: status, digest: json["digest"] as? String,
                                           total: total, completed: completed)
            await update(status, fraction)
            if status == "success" { return }
        }
        throw PullFailure.incomplete
    }

    private struct PullProgress {
        private struct Layer {
            let total: Double
            let completed: Double
        }

        private var layers: [String?: Layer] = [:]

        mutating func update(status: String, digest: String?, total: Double?, completed: Double?) -> Double? {
            switch status {
            case "verifying sha256 digest", "writing manifest", "removing any unused layers", "success":
                return 1
            default:
                break
            }

            // Ollama announces each layer separately and omits `completed` when it is zero.
            if let total, total.isFinite, total > 0 {
                let completed = completed ?? 0
                if completed.isFinite {
                    layers[digest] = Layer(total: total, completed: min(max(completed, 0), total))
                }
            }

            let totalBytes = layers.values.reduce(0) { $0 + $1.total }
            guard totalBytes > 0 else { return nil }
            let completedBytes = layers.values.reduce(0) { $0 + $1.completed }
            return completedBytes / totalBytes
        }
    }

    private enum PullFailure: LocalizedError {
        case httpStatus(Int)
        case server(String)
        case incomplete

        var errorDescription: String? {
            switch self {
            case let .httpStatus(status): "Ollama returned HTTP \(status)."
            case let .server(message): message
            case .incomplete: "Ollama didn’t finish the download."
            }
        }
    }

    /// Ollama's version string compared as dotted numbers; true when at least `minimum`.
    static func isAtLeast(_ version: String, _ minimum: String) -> Bool {
        let a = version.split(separator: ".").map { Int($0.prefix { $0.isNumber }) ?? 0 }
        let b = minimum.split(separator: ".").map { Int($0) ?? 0 }
        for i in 0..<max(a.count, b.count) {
            let x = i < a.count ? a[i] : 0, y = i < b.count ? b[i] : 0
            if x != y { return x > y }
        }
        return true
    }
}
