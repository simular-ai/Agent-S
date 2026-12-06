import AgentSCore
import Darwin
import Foundation

/// The transport can prove this follow-up never reached the model.
enum SteeringDeliveryError: Error {
    case notDelivered
}

/// The input side of one harness process. Delivery is confirmed by the harness.
@MainActor
final class TurnSteeringInput {
    let input = Pipe()
    private let writes = DispatchQueue(label: "agent-s.turn-steering")
    private let harness: Harness
    private var pending: (id: String, reply: CheckedContinuation<Void, Error>)?
    private(set) var isClosed = false

    init(harness: Harness) {
        self.harness = harness
        // The turn can exit between the readiness event and the write.
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
    }

    func writeInitial(_ message: Data) {
        let writer = input.fileHandleForWriting
        writes.async { [weak self] in
            do { try writer.write(contentsOf: message) }
            catch { Task { @MainActor in self?.close() } }
        }
    }

    func send(_ prompt: String, interrupt: Bool) async throws {
        guard !isClosed, pending == nil, prompt.utf8.count <= 65_536 else {
            throw SteeringDeliveryError.notDelivered
        }
        let id = UUID().uuidString.lowercased()
        let packet: Data
        if harness == .claudeCode {
            packet = try ClaudePromptImage.streamMessage(prompt: prompt, images: [], id: id, interrupt: interrupt)
        } else {
            var line = try JSONSerialization.data(withJSONObject: ["type": "agent_s_steer", "id": id, "text": prompt])
            line.append(0x0A)
            packet = line
        }
        let writer = input.fileHandleForWriting
        try await withCheckedThrowingContinuation { reply in
            pending = (id, reply)
            // SSH can stop reading before it notices a disconnection. Keep Stop responsive.
            writes.async { [weak self] in
                do { try writer.write(contentsOf: packet) }
                catch { Task { @MainActor in self?.writeFailed(id: id, error: error) } }
            }
        }
    }

    func acknowledge(id: String, accepted: Bool) -> Bool {
        guard let request = pending, request.id == id else { return false }
        pending = nil
        if accepted { request.reply.resume() }
        else { request.reply.resume(throwing: SteeringDeliveryError.notDelivered) }
        return accepted
    }

    func awaitClaudeInputAfterResult() -> Bool {
        guard let id = pending?.id else { return false }
        // Claude may have emitted this result before processing the steering message.
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(10))
            guard let self, self.pending?.id == id else { return }
            self.markUnconfirmed(id: id)
            self.close()
        }
        return true
    }

    func markUnconfirmed(id: String) {
        guard let request = pending, request.id == id else { return }
        pending = nil
        request.reply.resume(throwing: DeliveryUnconfirmed())
    }

    private struct DeliveryUnconfirmed: LocalizedError {
        var errorDescription: String? { "The agent didn’t acknowledge the message." }
    }

    func close() {
        guard !isClosed else { return }
        isClosed = true
        let writer = input.fileHandleForWriting
        writes.async { try? writer.close() }
        let request = pending
        pending = nil
        request?.reply.resume(throwing: CancellationError())
    }

    private func writeFailed(id: String, error: Error) {
        guard let request = pending, request.id == id else { return }
        pending = nil
        close()
        request.reply.resume(throwing: error)
    }
}
