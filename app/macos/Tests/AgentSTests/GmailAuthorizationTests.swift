import Foundation
import Testing
import AgentSCore
@testable import AgentS

struct GmailAuthorizationTests {
    @Test func requestsOnlyReadOnlyGmail() {
        #expect(GmailCLI.authorizationArguments("person@example.com") == [
            "auth", "add", "person@example.com", "--services", "gmail",
            "--gmail-scope", "readonly", "--no-include-granted-scopes", "--timeout=3m"
        ])
    }
}
