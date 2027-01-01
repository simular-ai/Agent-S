import Foundation
import Darwin

/// Opt in with AGENT_S_TIMING_LOG pointing to a private local JSONL file.
/// Only numeric metrics and internally generated identifiers are recorded.
enum MacTiming {
    static let path = ProcessInfo.processInfo.environment["AGENT_S_TIMING_LOG"]
    static var now: Double { ProcessInfo.processInfo.systemUptime }

    static func record(_ event: String, id: String, since: Double, values: [String: Int] = [:]) {
        guard let path else { return }
        let row: [String: Any] = ["event": event, "id": id, "ms": (now - since) * 1000,
                                  "time": Date().timeIntervalSince1970, "values": values]
        guard var bytes = try? JSONSerialization.data(withJSONObject: row) else { return }
        bytes.append(10)
        let fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
              info.st_uid == getuid(), info.st_mode & 0o077 == 0 else { return }
        _ = bytes.withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }
    }
}
