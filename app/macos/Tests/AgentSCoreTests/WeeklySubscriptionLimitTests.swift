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
        // Captured from Claude Code 2.1.339 with session metadata omitted.
        let line = #"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1796790000,"rateLimitType":"five_hour","overageStatus":"rejected","overageDisabledReason":"out_of_credits","isUsingOverage":false,"unifiedWindows":{"five_hour":{"utilization":0.01,"resetsAt":1796790000,"status":"allowed"},"seven_day":{"utilization":0.41,"resetsAt":1796914800,"status":"allowed"}}}}"#
        guard case let .weeklySubscriptionLimit(limit)? = ClaudeStream.parse(line: line).first else {
            Issue.record("Expected a weekly limit")
            return
        }
        #expect(limit.remainingPercent == 59)
        #expect(limit.resetsAt == Date(timeIntervalSince1970: 1796914800))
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

    @Test func requestsUsageOnlyWhenClaudeAdvertisesTheBuiltInCommandForASubscription() {
        let reply = #"{"type":"control_response","response":{"subtype":"success","request_id":"agent-s-usage","response":{"account":{"apiProvider":"firstParty","subscriptionType":"team"},"commands":[{"name":"usage","builtin":true}]}}}"#
        #expect(ClaudeUsageCheck.canRequestUsage(from: reply) == true)
        #expect(ClaudeUsageCheck.canRequestUsage(from: reply.replacingOccurrences(of: #""builtin":true"#, with: #""builtin":false"#)) == false)
        #expect(ClaudeUsageCheck.canRequestUsage(from: reply.replacingOccurrences(of: #""subscriptionType":"team""#, with: #""subscriptionType":null"#)) == false)
        #expect(ClaudeUsageCheck.canRequestUsage(from: reply.replacingOccurrences(of: "agent-s-usage", with: "other")) == nil)
    }

    @Test func readsAllModelsFromTheLocalClaudeUsageResult() throws {
        let now = Date(timeIntervalSince1970: 1796772854)
        let result = #"{"type":"result","subtype":"success","is_error":false,"usage":{"input_tokens":0,"output_tokens":0},"result":"You are currently using your subscription to power your Claude Code usage\n\nCurrent session: 1% used · resets Dec 9 at 4:20am (UTC)\nCurrent week (all models): 42% used · resets Dec 10 at 3pm (UTC)\nCurrent week (Sonnet only): 9% used · resets Dec 11 at 3pm (UTC)"}"#
        let limit = try #require(ClaudeUsageCheck.weeklyLimit(from: result, now: now))
        #expect(limit.remainingPercent == 58)
        #expect(limit.resetsAt == Date(timeIntervalSince1970: 1796914800))
        #expect(ClaudeUsageCheck.weeklyLimit(from: result, now: limit.resetsAt) == nil)
        #expect(ClaudeUsageCheck.weeklyLimit(from: result.replacingOccurrences(of: #""output_tokens":0"#, with: #""output_tokens":1"#), now: now) == nil)
    }

    @Test func readsAClaudeResetInTheNewYear() throws {
        let clock = ISO8601DateFormatter()
        let now = try #require(clock.date(from: "2026-12-31T23:00:00Z"))
        let result = #"{"type":"result","subtype":"success","is_error":false,"usage":{"input_tokens":0,"output_tokens":0},"result":"Current week (all models): 9% used · resets Jan 1 at 12:15am (UTC)"}"#
        let limit = try #require(ClaudeUsageCheck.weeklyLimit(from: result, now: now))
        #expect(limit.resetsAt == clock.date(from: "2027-01-01T00:15:00Z"))
    }
}
