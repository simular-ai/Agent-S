import Foundation

public enum SendableJSONValue: Sendable, Codable, Equatable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([SendableJSONValue])
    case object([String: SendableJSONValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? container.decode(Double.self) {
            self = .number(n)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let arr = try? container.decode([SendableJSONValue].self) {
            self = .array(arr)
        } else if let dict = try? container.decode([String: SendableJSONValue].self) {
            self = .object(dict)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unknown JSON value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let b):
            try container.encode(b)
        case .number(let n):
            try container.encode(n)
        case .string(let s):
            try container.encode(s)
        case .array(let arr):
            try container.encode(arr)
        case .object(let dict):
            try container.encode(dict)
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
    private var pendingContinuations: [UUID: CheckedContinuation<String, Error>] = [:]

    public init(binaryPath: String? = nil) {
        let path = binaryPath ?? Bundle.main.path(forResource: "agents-core", ofType: nil) ?? "/usr/local/bin/agents-core"
        if FileManager.default.fileExists(atPath: path) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: path)
            let inPipe = Pipe()
            let outPipe = Pipe()
            proc.standardInput = inPipe
            proc.standardOutput = outPipe
            
            self.process = proc
            self.stdinPipe = inPipe
            self.stdoutPipe = outPipe
        }
    }

    public func start() throws {
        guard let proc = process, !proc.isRunning else { return }
        guard let outPipe = stdoutPipe else { return }
        
        proc.terminationHandler = { [weak self] _ in
            Task { [weak self] in
                await self?.handleTermination()
            }
        }

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { return }
            Task { [weak self] in
                await self?.appendData(data)
            }
        }

        try proc.run()
    }

    private func handleTermination() {
        for (_, cont) in pendingContinuations {
            cont.resume(throwing: SharedCoreError.processNotRunning)
        }
        pendingContinuations.removeAll()
    }

    private func appendData(_ data: Data) {
        readBuffer.append(data)
        while let newlineRange = readBuffer.range(of: Data([0x0A])) {
            let lineData = readBuffer.subdata(in: 0..<newlineRange.lowerBound)
            readBuffer.removeSubrange(0..<newlineRange.upperBound)
            if let line = String(data: lineData, encoding: .utf8), !line.isEmpty {
                if let firstKey = pendingContinuations.keys.first, let cont = pendingContinuations.removeValue(forKey: firstKey) {
                    cont.resume(returning: line)
                }
            }
        }
    }

    public func normalizeQuota(provider: String, rawData: [String: SendableJSONValue]) async throws -> NormalizedQuotaResponse {
        let payload: [String: SendableJSONValue] = [
            "provider": .string(provider),
            "raw_data": .object(rawData)
        ]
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

    public func sendRaw(action: String, payload: [String: SendableJSONValue]) async throws -> String {
        try start()

        guard let stdin = stdinPipe?.fileHandleForWriting,
              let proc = process, proc.isRunning else {
            throw SharedCoreError.processNotRunning
        }

        let request: [String: SendableJSONValue] = [
            "action": .string(action),
            "payload": .object(payload)
        ]
        let data = try JSONEncoder().encode(request)
        guard var str = String(data: data, encoding: .utf8) else {
            throw SharedCoreError.encodingError
        }
        str.append("\n")
        guard let writeData = str.data(using: .utf8) else {
            throw SharedCoreError.encodingError
        }

        let reqId = UUID()
        return try await withTaskCancellationHandler {
            try await withThrowingTaskGroup(of: String.self) { group in
                group.addTask {
                    try await withCheckedThrowingContinuation { continuation in
                        Task {
                            await self.registerContinuation(id: reqId, continuation: continuation)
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
        } onCancel: {
            Task { [weak self] in
                await self?.cancelRequest(id: reqId)
            }
        }
    }

    private func registerContinuation(id: UUID, continuation: CheckedContinuation<String, Error>) {
        pendingContinuations[id] = continuation
    }

    private func cancelRequest(id: UUID) {
        if let cont = pendingContinuations.removeValue(forKey: id) {
            cont.resume(throwing: SharedCoreError.timeout)
        }
    }

    deinit {
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminate()
    }
}
