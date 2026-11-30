import Foundation

/// openrouter.ai decides which app a request belongs to from two headers. Without them the spend
/// from Agent S's own turns is filed under "Unknown" on the usage page, so every request the
/// loopback proxy forwards carries the same pair.
///
/// The labels are deliberately constant. A per-version or per-agent value would split one product
/// into many rows, and anything user-specific would hand an identifier to a third party. They are
/// labels only: no cost, routing or model effect, and the proxy never returns them to the guest.
public enum OpenRouterAttribution {
    public static let title = "Agent S"
    /// The public site rather than a repo or deep link, so the label survives link changes.
    public static let referer = "https://agent-s.ai"

    public struct Header: Equatable, Sendable {
        public let name: String
        public let value: String

        public init(name: String, value: String) {
            self.name = name
            self.value = value
        }
    }

    /// Added to every upstream request, after the inbound headers are filtered.
    public static let headers = [
        Header(name: "X-Title", value: title),
        Header(name: "HTTP-Referer", value: referer),
    ]

    /// Lower-cased names that must never survive from the guest: the agent inside the sandbox talks
    /// to the proxy, so a tool or a page it loads could otherwise relabel the app's spend.
    public static let reservedNames: Set<String> = Set(headers.map { $0.name.lowercased() })

    /// The headers to forward upstream: `incoming` without the attribution pair, which is appended
    /// with the app's own values. Kept here so the proxy's rule can be tested without a socket.
    public static func forwarded(from incoming: [(String, String)]) -> [Header] {
        incoming
            .filter { !reservedNames.contains($0.0.lowercased()) }
            .map { Header(name: $0.0, value: $0.1) }
            + headers
    }
}
