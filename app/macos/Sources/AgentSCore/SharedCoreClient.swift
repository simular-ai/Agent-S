import Foundation

public final class SharedCoreClient {
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private let queue = DispatchQueue(label: "ai.simular.agents-core-client")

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

    public func send(action: String, payload: [String: Any], completion: @escaping (Result<[String: Any], Error>) -> Void) {
        queue.async {
            guard let stdin = self.stdinPipe?.fileHandleForWriting,
                  let stdout = self.stdoutPipe?.fileHandleForReading else {
                completion(.failure(NSError(domain: "SharedCoreClient", code: -1, userInfo: [NSLocalizedDescriptionKey: "Process not running"])))
                return
            }

            let request: [String: Any] = ["action": action, "payload": payload]
            guard let data = try? JSONSerialization.data(withJSONObject: request),
                  var str = String(data: data, encoding: .utf8) else {
                completion(.failure(NSError(domain: "SharedCoreClient", code: -2, userInfo: [NSLocalizedDescriptionKey: "Encoding error"])))
                return
            }
            str.append("\n")
            if let writeData = str.data(using: .utf8) {
                stdin.write(writeData)
            }
            // Read response line
            let availableData = stdout.availableData
            if let res = try? JSONSerialization.jsonObject(with: availableData) as? [String: Any] {
                completion(.success(res))
            } else {
                completion(.failure(NSError(domain: "SharedCoreClient", code: -3, userInfo: [NSLocalizedDescriptionKey: "Invalid response"])))
            }
        }
    }

    deinit {
        process?.terminate()
    }
}
