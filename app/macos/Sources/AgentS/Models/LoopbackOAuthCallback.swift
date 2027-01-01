import AgentSCore
import Foundation
import Network

final class LoopbackOAuthCallback: @unchecked Sendable {
    enum Event: Equatable, Sendable {
        case ready(UInt16)
        case callback(BoxOAuthRequest.Callback)
    }

    let events: AsyncStream<Event>
    private let continuation: AsyncStream<Event>.Continuation
    private let listener: NWListener
    private let queue = DispatchQueue(label: "ai.simular.agent-s.loopback-oauth")
    private let host: String
    private let service: String
    private let state: String
    private var accepted = false

    init(port: NWEndpoint.Port = .any, host: String = "127.0.0.1", state: String, service: String) throws {
        self.host = host
        self.service = service
        self.state = state
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: port)
        listener = try NWListener(using: parameters)
        (events, continuation) = AsyncStream.makeStream()
        listener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                guard let self else { return }
                if let boundPort = self.listener.port {
                    self.continuation.yield(.ready(boundPort.rawValue))
                } else {
                    self.continuation.finish()
                }
            case .failed, .waiting, .cancelled: self?.continuation.finish()
            default: break
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { connection.cancel(); return }
            connection.start(queue: self.queue)
            self.queue.asyncAfter(deadline: .now() + 5) { [weak connection] in connection?.cancel() }
            self.read(connection, bytes: Data())
        }
        listener.start(queue: queue)
    }

    func cancel() {
        listener.cancel()
        continuation.finish()
    }

    private func read(_ connection: NWConnection, bytes: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] data, _, complete, error in
            guard let self, error == nil else { connection.cancel(); return }
            var bytes = bytes
            if let data { bytes.append(data) }
            guard bytes.count <= 16_384 else { connection.cancel(); return }
            if let end = bytes.range(of: Data("\r\n\r\n".utf8)) {
                let request = String(decoding: bytes[..<end.upperBound], as: UTF8.self)
                let callback = self.listener.port.flatMap { port in
                    self.accepted ? nil : BoxOAuthRequest.callback(
                        from: request, port: port.rawValue, state: self.state, host: self.host)
                }
                if let callback {
                    self.accepted = true
                    self.continuation.yield(.callback(callback))
                }
                let status = callback == nil ? "400 Bad Request" : "200 OK"
                let message = callback == nil ? "Invalid sign-in callback." : "Return to Agent S. You can close this tab."
                let body = "<!doctype html><meta charset=utf-8><title>\(self.service)</title><p>\(message)</p>"
                let response = "HTTP/1.1 \(status)\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: \(body.utf8.count)\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n\(body)"
                connection.send(content: Data(response.utf8), completion: .contentProcessed { _ in connection.cancel() })
            } else if complete {
                connection.cancel()
            } else {
                self.read(connection, bytes: bytes)
            }
        }
    }
}
