import Foundation

public struct WeeklySubscriptionLimit: Equatable, Sendable {
    public let remainingPercent: Int
    public let resetsAt: Date

    private init?(usedPercent: Double, resetsAt: Double) {
        guard (0...100).contains(usedPercent), resetsAt.isFinite, resetsAt > 0 else { return nil }
        remainingPercent = Int((100 - usedPercent).rounded())
        self.resetsAt = Date(timeIntervalSince1970: resetsAt)
    }

    /// Both the app-server reply and change notification include the default Codex bucket.
    public static func codex(from payload: [String: Any]) -> Self? {
        let buckets = payload["rateLimitsByLimitId"] as? [String: Any]
        guard let snapshot = (buckets?["codex"] ?? payload["rateLimits"]) as? [String: Any],
              (snapshot["limitId"] as? String ?? "codex") == "codex" else { return nil }
        for key in ["primary", "secondary"] {
            guard let window = snapshot[key] as? [String: Any],
                  window["windowDurationMins"] as? Int == 7 * 24 * 60,
                  let used = window["usedPercent"] as? Int,
                  let reset = window["resetsAt"] as? Int else { continue }
            return Self(usedPercent: Double(used), resetsAt: Double(reset))
        }
        return nil
    }

    static func claude(from info: [String: Any]) -> Self? {
        let windows = info["unifiedWindows"] as? [String: Any]
        // Newer streams can report the weekly window alongside a different active limit.
        let weekly = windows?["seven_day"] as? [String: Any]
        guard let window = weekly ?? (info["rateLimitType"] as? String == "seven_day" ? info : nil),
              let used = window["utilization"] as? Double,
              let reset = window["resetsAt"] as? Double else { return nil }
        return Self(usedPercent: used * 100, resetsAt: reset)
    }
}
