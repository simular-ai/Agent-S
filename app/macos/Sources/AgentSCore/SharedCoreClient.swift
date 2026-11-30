import Foundation

public struct AnySendableJSON: Sendable, Codable {
    public let value: Any

    public init(_ value: Any) {
        self.value = value
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let bool = try? container.decode(Bool.self) {
            value = bool
        } else if let int = try? container.decode(Int.self) {
            value = int
        } else if let double = try? container.decode(Double.self) {
            value = double
        } else if let string = try? container.decode(String.self) {
            value = string
        } else if let array = try? container.decode([AnySendableJSON].self) {
            value = array.map { $0.value }
        } else if let dict = try? container.decode([String: AnySendableJSON].self) {
            value = dict.mapValues { $0.value }
        } else {
            value = ()
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch value {
        case let bool as Bool:
            try container.encode(bool)
        case let int as Int:
            try container.encode(int)
        case let double as Double:
            try container.encode(double)
        case let string as String:
            try container.encode(string)
        case let array as [Any]:
            try container.encode(array.map { AnySendableJSON($0) })
        case let dict as [String: Any]:
            try container.encode(dict.mapValues { AnySendableJSON($0) })
        default:
            try container.encodeNil()
        }
    }
}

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
    private var readBuffer = Data()
    private var pendingContinuations: [CheckedContinuation<String, Error>] = []

    public init(binaryPath: String? = nil) {
        let path = binaryPath ?? Bundle.main.path(forResource: "agents-core", ofType: nil) ?? "/usr/local/bin/agents-core"
        if FileManager.default.fileExists(atPath: path) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: path)
            let inPipe = Pipe()
            let outPipe = Pipe()
            proc.standardInput = inPipe
            proc.standardOutput = outPipe
            
            proc.terminationHandler = { [weak self] _ in
                Task { [weak self] in
                    await self?.handleTermination()
                }
            }

            do {
                try proc.run()
                self.process = proc
                self.stdinPipe = inPipe
                self.stdoutPipe = outPipe
                setupReadLoop(pipe: outPipe)
            } catch {
                print("Failed to start agents-core: \(error)")
            }
        }
    }

    private func handleTermination() {
        while !pendingContinuations.isEmpty {
            let cont = pendingContinuations.removeFirst()
            cont.resume(throwing: SharedCoreError.processNotRunning)
        }
    }

    private func setupReadLoop(pipe: Pipe) {
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { return }
            Task { [weak self] in
                await self?.appendData(data)
            }
        }
    }

    private func appendData(_ data: Data) {
        readBuffer.append(data)
        while let newlineRange = readBuffer.range(of: Data([0x0A])) {
            let lineData = readBuffer.subdata(in: 0..<newlineRange.lowerBound)
            readBuffer.removeSubrange(0..<newlineRange.upperBound)
            if let line = String(data: lineData, encoding: .utf8), !line.isEmpty {
                if !pendingContinuations.isEmpty {
                    let cont = pendingContinuations.removeFirst()
                    cont.resume(returning: line)
                }
            }
        }
    }

    public func normalizeQuota(provider: String, rawData: [String: AnySendableJSON]) async throws -> NormalizedQuotaResponse {
        let payload = ["provider": AnySendableJSON(provider), "raw_data": AnySendableJSON(rawData)]
        let rawLine = try await sendRaw(action: "NormalizeQuota", payload: payload)
        
        guard let lineData = rawLine.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
              let status = json["status"] as? String else {
            throw SharedCoreError.invalidResponse("Malformed response")
        }

        if status == "Ok", let data = json["data"] {
            let encodedData = try JSONSerialization.data(withJSONObject: data)
            return try JSONDecoder().decode(NormalizedQuotaResponse.self, from: encodedData)
        } else if let errorMsg = json["data"] as? String {
            throw SharedCoreError.helperError(errorMsg)
        }
        throw SharedCoreError.invalidResponse("Unknown status")
    }

    public func sendRaw(action: String, payload: [String: AnySendableJSON]) async throws -> String {
        guard let stdin = stdinPipe?.fileHandleForWriting,
              let proc = process, proc.isRunning else {
            throw SharedCoreError.processNotRunning
        }

        let request = ["action": AnySendableJSON(action), "payload": AnySendableJSON(payload)]
        let data = try JSONEncoder().encode(request)
        guard var str = String(data: data, encoding: .utf8) else {
            throw SharedCoreError.encodingError
        }
        str.append("\n")
        guard let writeData = str.data(using: .utf8) else {
            throw SharedCoreError.encodingError
        }

        return try await withThrowingTaskGroup(of: String.self) { group in
            group.addTask {
                try await withCheckedThrowingContinuation { continuation in
                    Task {
                        await self.addContinuation(continuation)
                        do {
                            try stdin.write(contentsOf: writeData)
                        } catch {
                            continuation.resume(throwing: error)
                        }
                    }
                }
            }
            group.addTask {
                try await Task.sleep(nanoseconds: 5_000_000_000)
                throw SharedCoreError.timeout
            }
            let result = try await group.next()!
            group.cancelAll()
            return result
        }
    }

    private func addContinuation(_ cont: CheckedContinuation<String, Error>) {
        pendingContinuations.append(cont)
    }

    deinit {
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminate()
    }
}
