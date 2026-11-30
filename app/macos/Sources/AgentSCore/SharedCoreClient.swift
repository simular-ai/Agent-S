import Foundation

public struct NormalizedQuotaResponse: Decodable, Equatable {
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

public enum SharedCoreError: LocalizedError {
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

public final class SharedCoreClient {
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private let queue = DispatchQueue(label: "ai.simular.agents-core-client")
    private var pendingContinuations: [(Result<Any, Error>) -> Void] = []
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
            proc.terminationHandler = { [weak self] _ in
                self?.handleProcessTermination()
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

    private func handleProcessTermination() {
        queue.async {
            while !self.pendingContinuations.isEmpty {
                let cont = self.pendingContinuations.removeFirst()
                cont(.failure(SharedCoreError.processNotRunning))
            }
        }
    }

    private func setupReadLoop(pipe: Pipe) {
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            guard let self = self else { return }
            let data = handle.availableData
            if data.isEmpty { return }
            self.queue.async {
                self.readBuffer.append(data)
                while let newlineRange = self.readBuffer.range(of: Data([0x0A])) {
                    let lineData = self.readBuffer.subdata(in: 0..<newlineRange.lowerBound)
                    self.readBuffer.removeSubrange(0..<newlineRange.upperBound)
                    if let line = String(data: lineData, encoding: .utf8), !line.isEmpty {
                        if !self.pendingContinuations.isEmpty {
                            let continuation = self.pendingContinuations.removeFirst()
                            self.dispatchResponse(line: line, continuation: continuation)
                        }
                    }
                }
            }
        }
    }

    private func dispatchResponse(line: String, continuation: @escaping (Result<Any, Error>) -> Void) {
        guard let lineData = line.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] else {
            continuation(.failure(SharedCoreError.invalidResponse("Malformed JSON")))
            return
        }

        if let status = json["status"] as? String {
            if status == "Ok", let data = json["data"] {
                continuation(.success(data))
            } else if let errorMsg = json["data"] as? String {
                continuation(.failure(SharedCoreError.helperError(errorMsg)))
            } else {
                continuation(.failure(SharedCoreError.invalidResponse("Unknown status format")))
            }
        } else {
            continuation(.failure(SharedCoreError.invalidResponse("Missing status field")))
        }
    }

    public func normalizeQuota(provider: String, rawData: [String: Any], completion: @escaping (Result<NormalizedQuotaResponse, Error>) -> Void) {
        send(action: "NormalizeQuota", payload: ["provider": provider, "raw_data": rawData]) { result in
            switch result {
            case .success(let jsonVal):
                do {
                    let data = try JSONSerialization.data(withJSONObject: jsonVal)
                    let decoded = try JSONDecoder().decode(NormalizedQuotaResponse.self, from: data)
                    completion(.success(decoded))
                } catch {
                    completion(.failure(SharedCoreError.invalidResponse(error.localizedDescription)))
                }
            case .failure(let err):
                completion(.failure(err))
            }
        }
    }

    public func send(action: String, payload: Any, completion: @escaping (Result<Any, Error>) -> Void) {
        queue.async {
            guard let stdin = self.stdinPipe?.fileHandleForWriting,
                  let proc = self.process, proc.isRunning else {
                completion(.failure(SharedCoreError.processNotRunning))
                return
            }

            let request: [String: Any] = ["action": action, "payload": payload]
            guard let data = try? JSONSerialization.data(withJSONObject: request),
                  var str = String(data: data, encoding: .utf8) else {
                completion(.failure(SharedCoreError.encodingError))
                return
            }
            str.append("\n")
            guard let writeData = str.data(using: .utf8) else {
                completion(.failure(SharedCoreError.encodingError))
                return
            }

            self.pendingContinuations.append(completion)
            stdin.write(writeData)
        }
    }

    deinit {
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminate()
    }
}
