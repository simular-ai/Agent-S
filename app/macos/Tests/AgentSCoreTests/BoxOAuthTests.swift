import AgentSCore
import Foundation
import Testing

struct BoxOAuthTests {
    @Test func pkceUsesURLSafeRandomSecretsAndSHA256() throws {
        let secret = try BoxOAuthRequest.randomSecret()
        #expect(secret.count == 43)
        #expect(secret.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "_-".contains($0)) })
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        #expect(BoxOAuthRequest.challenge(for: verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")
    }

    @Test func authorizationReplacesReservedQueryItems() throws {
        let endpoint = try #require(URL(string: "https://box.simular.ai/oauth/authorize?client_id=old&hint=box"))
        let redirect = try #require(URL(string: "http://127.0.0.1:48321/callback"))
        let url = try #require(BoxOAuthRequest.authorizationURL(
            endpoint: endpoint, resource: AgentEndpoint.boxDefault, clientID: "client+1", redirect: redirect,
            state: "state", verifier: "verifier", scope: "boxes connect openid email"))
        let items = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
        let values = Dictionary(grouping: items, by: \.name).mapValues { $0.compactMap(\.value) }
        #expect(values == [
            "hint": ["box"], "client_id": ["client+1"], "response_type": ["code"],
            "redirect_uri": [redirect.absoluteString], "resource": [AgentEndpoint.boxDefault.absoluteString],
            "state": ["state"], "code_challenge": [BoxOAuthRequest.challenge(for: "verifier")],
            "code_challenge_method": ["S256"], "scope": ["boxes connect openid email"],
        ])
        let form = BoxOAuthRequest.formBody([URLQueryItem(name: "code", value: "a+b c")])
        #expect(String(decoding: form, as: UTF8.self) == "code=a%2Bb%20c")
    }

    @Test func callbackChecksPathStateAndBrowserHeaders() {
        func callback(_ target: String, headers: String = "Host: 127.0.0.1:48321\r\nUser-Agent: Safari") -> BoxOAuthRequest.Callback? {
            BoxOAuthRequest.callback(from: "GET \(target) HTTP/1.1\r\n\(headers)\r\n\r\n", port: 48321, state: "expected")
        }
        #expect(callback("/callback?code=correct&state=expected") == .code("correct"))
        #expect(callback("/callback?error=access_denied&state=expected") == .denied)
        #expect(callback("/callback?error=server_error&state=expected") == .failed)
        #expect(callback("/favicon.ico?code=correct&state=expected") == nil)
        #expect(callback("/callback?code=correct&state=wrong") == nil)
        #expect(callback("/callback?code=correct&state=wrong&state=expected") == nil)
        #expect(callback("/callback?code=correct&error=access_denied&state=expected") == nil)
        #expect(callback("/callback?code=correct&state=expected", headers: "Host: 127.0.0.1:48321") == nil)
    }
}
