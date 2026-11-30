import XCTest
@testable import AgentSCore

final class SharedCoreClientTests: XCTestCase {
    func testSendableJSONValueEncoding() throws {
        let value: SendableJSONValue = .object([
            "provider": .string("codex"),
            "raw_data": .object([
                "percent_left": .number(75),
                "is_shared": .bool(true)
            ])
        ])
        let data = try JSONEncoder().encode(value)
        let decoded = try JSONDecoder().decode(SendableJSONValue.self, from: data)
        XCTAssertEqual(value, decoded)
    }

    func testNormalizedQuotaResponseDecoding() throws {
        let jsonStr = """
        {
            "percent_left": 80,
            "reset_time": "2026-12-05T00:00:00Z",
            "label": "Weekly limit · 80% left",
            "is_shared": false
        }
        """
        let data = jsonStr.data(using: .utf8)!
        let resp = try JSONDecoder().decode(NormalizedQuotaResponse.self, from: data)
        XCTAssertEqual(resp.percentLeft, 80)
        XCTAssertEqual(resp.label, "Weekly limit · 80% left")
        XCTAssertFalse(resp.isShared)
    }
}
