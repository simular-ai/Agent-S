import Foundation
import Testing
@testable import AgentSCore

@Suite("Weekly subscription limits")
struct WeeklySubscriptionLimitTests {
    @Test func findsTheCodexWeekInTheMainBucket() throws {
        let limit = try #require(WeeklySubscriptionLimit.codex(from: [
            "rateLimits": ["secondary": ["windowDurationMins": 10080, "usedPercent": 41, "resetsAt": 2000000000]],
            "rateLimitsByLimitId": [
                "codex": ["primary": ["windowDurationMins": 300, "usedPercent": 100, "resetsAt": 1999999000],
                          "secondary": ["windowDurationMins": 10080, "usedPercent": 97, "resetsAt": 2000000000]],
                "other": ["secondary": ["windowDurationMins": 10080, "usedPercent": 100, "resetsAt": 2000000000]],
            ],
        ]))
        #expect(limit.remainingPercent == 3)
        #expect(limit.resetsAt == Date(timeIntervalSince1970: 2000000000))
    }

    @Test func readsASingleWeeklyWindowFromACodexNotification() {
        let limits = ["rateLimits": ["limitId": "codex",
                                    "primary": ["windowDurationMins": 10080, "usedPercent": 100, "resetsAt": 2000000000]]] as [String: Any]
        #expect(WeeklySubscriptionLimit.codex(from: limits)?.remainingPercent == 0)
    }

    @Test func skipsShortAndModelSpecificCodexLimits() {
        #expect(WeeklySubscriptionLimit.codex(from: [
            "rateLimits": ["limitId": "codex", "primary": ["windowDurationMins": 300, "usedPercent": 99, "resetsAt": 2000000000]],
        ]) == nil)
        #expect(WeeklySubscriptionLimit.codex(from: [
            "rateLimits": ["limitId": "other", "secondary": ["windowDurationMins": 10080, "usedPercent": 99, "resetsAt": 2000000000]],
        ]) == nil)
    }

    @Test func readsClaudesWeeklyWindowEvenWhenTheActiveLimitIsFiveHours() {
        let line = #"{"type":"rate_limit_event","rate_limit_info":{"rateLimitType":"five_hour","utilization":0.45,"resetsAt":1999999000,"unifiedWindows":{"seven_day":{"utilization":0.97,"resetsAt":2000000000}}}}"#
        guard case let .weeklySubscriptionLimit(limit)? = ClaudeStream.parse(line: line).first else {
            Issue.record("Expected a weekly limit")
            return
        }
        #expect(limit.remainingPercent == 3)
        #expect(limit.resetsAt == Date(timeIntervalSince1970: 2000000000))
    }

    @Test func acceptsOlderClaudeWeeklyEventsButSkipsModelLimitsAndIncompleteData() {
        let weekly = #"{"type":"rate_limit_event","rate_limit_info":{"rateLimitType":"seven_day","utilization":0.5,"resetsAt":2000000000}}"#
        let model = #"{"type":"rate_limit_event","rate_limit_info":{"rateLimitType":"seven_day_opus","utilization":1,"resetsAt":2000000000}}"#
        let missing = #"{"type":"rate_limit_event","rate_limit_info":{"rateLimitType":"seven_day","resetsAt":2000000000}}"#
        let invalid = #"{"type":"rate_limit_event","rate_limit_info":{"rateLimitType":"seven_day","utilization":1.5,"resetsAt":2000000000}}"#
        #expect(ClaudeStream.parse(line: weekly).count == 1)
        #expect(ClaudeStream.parse(line: model).isEmpty)
        #expect(ClaudeStream.parse(line: missing).isEmpty)
        #expect(ClaudeStream.parse(line: invalid).isEmpty)
    }
}
