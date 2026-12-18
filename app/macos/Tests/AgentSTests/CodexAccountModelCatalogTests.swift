import Foundation
import Testing
@testable import AgentS

struct CodexAccountModelCatalogTests {
    @Test(arguments: ["signed-out", "account-error", "signed-in"])
    @MainActor func loadsModelsIndependentlyOfAccountStatus(scenario: String) async throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-u", "-c", #"""
        import json
        import sys

        scenario = sys.argv[1]
        for line in sys.stdin:
            request = json.loads(line)
            if "id" not in request:
                continue
            response = {"id": request["id"]}
            method = request["method"]
            if method == "initialize":
                response["result"] = {}
            elif method == "account/read":
                if scenario == "account-error":
                    response["error"] = {"code": -32601, "message": "Unavailable"}
                else:
                    account = {"type": "chatgpt"} if scenario == "signed-in" else None
                    response["result"] = {"account": account}
            elif method == "model/list":
                if request["params"].get("cursor") == "next":
                    response["result"] = {"data": [{"model": "second-model"}], "nextCursor": None}
                else:
                    response["result"] = {"data": [{"model": "first-model", "isDefault": True}],
                                          "nextCursor": "next"}
            else:
                sys.exit(1)
            print(json.dumps(response), flush=True)
        """#, scenario]

        let result = try await CodexAccount.modelCatalog(process: process)

        #expect(result.modelCatalog.models.map(\.id) == ["first-model", "second-model"])
        #expect(result.modelCatalog.defaultModel?.id == "first-model")
        let expectedStatus: AccountModelCatalog.CodexSignIn = switch scenario {
        case "signed-out": .signedOut
        case "signed-in": .signedIn
        default: .unknown
        }
        #expect(result.codexSignIn == expectedStatus)
    }
}
