import Foundation

public struct NormalizedQuotaResponse: Decodable, Sendable, Equatable {
    public let percentLeft: UInt32
    public let resetTime: String?
    public let label: String
    public let isShared: Bool

    enum CodingKeys: String, CodingKey {
        case percentLeft = "percent_left"
        case resetTime = "reset_time"
        case label
        case isShared = "is_shared"
    }
}

public enum SharedCoreError: LocalizedError, Sendable {
    case processNotRunning
    case encodingError
    case invalidResponse(String)
    case helperError(String)
    case timeout

    public var errorDescription: String? {
        switch self {
        case .processNotRunning: return "Shared core process is not running"
        case .encodingError: return "Failed to encode request payload"
        case .invalidResponse(let msg): return "Invalid IPC response: \(msg)"
        case .helperError(let msg): return "Shared core error: \(msg)"
        case .timeout: return "Request timed out waiting for helper"
        }
    }
}

public actor SharedCoreClient {
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var pendingContinuations: [CheckedContinuation<Any, Error>] = []
    private var readBuffer = Data()

    public init(binaryPath: String? = nil) {
        let path = binaryPath ?? Bundle.main.path(forResource: "agents-core", ofType: nil) ?? "/usr/local/bin/agents-core"
        if FileManager.default.fileExists(atPath: path) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: path)
            let inPipe = Pipe()
            let outPipe = Pipe()
            proc.standardInput = inPipe
            proc.standardOutput = outPipe
            
            do {
                try proc.run()
                self.process = proc
                self.stdinPipe = inPipe
                self.stdoutPipe = outPipe
            } catch {
                print("Failed to start agents-core: \(error)")
            }
        }
    }

    public func normalizeQuota(provider: String, rawData: [String: Any]) async throws -> NormalizedQuotaResponse {
        let res = try await send(action: "NormalizeQuota", payload: ["provider": provider, "raw_data": rawData])
        let data = try JSONSerialization.data(withJSONObject: res)
        return try JSONDecoder().decode(NormalizedQuotaResponse.self, from: data)
    }

    public func send(action: String, payload: Any) async throws -> Any {
        guard let stdin = stdinPipe?.fileHandleForWriting,
              let proc = process, proc.isRunning else {
            throw SharedCoreError.processNotRunning
        }

        let request: [String: Any] = ["action": action, "payload": payload]
        guard let data = try? JSONSerialization.data(withJSONObject: request),
              var str = String(data: data, encoding: .utf8) else {
            throw SharedCoreError.encodingError
        }
        str.append("\n")
        guard let writeData = str.data(using: .utf8) else {
            throw SharedCoreError.encodingError
        }

        try stdin.write(contentsOf: writeData)

        // Read response line with timeout
        guard let stdout = stdoutPipe?.fileHandleForReading else {
            throw SharedCoreError.processNotRunning
        }

        let available = stdout.availableData
        guard !available.isEmpty,
              let json = try? JSONSerialization.jsonObject(with: available) as? [String: Any] else {
            throw SharedCoreError.invalidResponse("Invalid JSON data")
        }

        if let status = json["status"] as? String {
            if status == "Ok", let respData = json["data"] {
                return respData
            } else if let errorMsg = json["data"] as? String {
                throw SharedCoreError.helperError(errorMsg)
            }
        }
        throw SharedCoreError.invalidResponse("Missing status")
    }

    deinit {
        process?.terminate()
    }
}
