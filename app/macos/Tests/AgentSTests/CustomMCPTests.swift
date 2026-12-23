import Foundation
import Testing
@testable import AgentS

struct CustomMCPTests {
    @Test func accessIsScopedAndOffByDefault() {
        var server = MCPServer(name: "Example", endpoint: "https://example.org/mcp")
        server.allowed = ["echo"]
        #expect(!server.permits("echo"))
        server.enabled = true
        #expect(server.permits("echo"))
        #expect(!server.permits("other"))
        #expect(MCPServer.key(UUID()).name != MCPServer.key(UUID()).name)
        #expect(server.valid)
        for endpoint in ["http://example.org", "https://user@example.org", "file:///tmp/example"] {
            server.endpoint = endpoint
            #expect(!server.valid)
        }
    }

    private func local() throws -> MCPServer {
        let script = """
        import json,sys,os
        assert os.environ.get('MCP_TOKEN') == 'fixture'
        assert 'HOME' not in os.environ
        for line in sys.stdin:
            m=json.loads(line)
            if 'id' not in m: continue
            if m['method']=='initialize': result={'protocolVersion':'2025-06-18'}
            elif m['method']=='tools/list':
                result={'tools':[{'name':'echo'}]} if m['params'] else {'tools':[], 'nextCursor':'next'}
            else: result={'content':[{'type':'text','text':m['params']['arguments']['value']}]}
            print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':result}),flush=True)
        """
        let args = String(decoding: try JSONEncoder().encode(["-I", "-c", script]), as: UTF8.self)
        return MCPServer(name: "Fixture", local: true, endpoint: "/usr/bin/python3", arguments: args,
                         token: "fixture", enabled: true, allowed: ["echo"])
    }

    @Test func stdioDiscoveryAndCalls() async throws {
        let server = try local()
        let result = try await CustomMCP(server).execute()
        #expect((result["tools"] as? [[String: String]])?.first?["name"] == "echo")
        let reply = try await CustomMCP(server).execute(tool: "echo", arguments: ["value": "hello"])
        #expect((reply["content"] as? [[String: String]])?.first?["text"] == "hello")
        await #expect(throws: MCPFailure.self) { _ = try await CustomMCP(server).execute(tool: "other") }
    }

    @MainActor @Test func revocationDuringHandshakeStopsInvocation() async throws {
        let server = try local()
        var checks = 0
        do {
            _ = try await CustomMCP(server).execute(tool: "echo") {
                checks += 1
                return checks == 1
            }
            Issue.record("Revoked call succeeded")
        } catch MCPFailure.invalid { #expect(checks == 2) }
    }

    @Test func httpUsesBearerSessionAndEventStream() async throws {
        let fixture = Process(), pipe = Pipe()
        fixture.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        fixture.arguments = ["-I", "-c", #"""
        import json,http.server
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                assert self.headers['Authorization']=='Bearer fixture'
                message=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                init=message['method']=='initialize'
                if not init:
                    assert self.headers['Mcp-Session-Id']=='session'
                    assert self.headers['MCP-Protocol-Version']=='2025-06-18'
                if 'id' not in message:
                    self.send_response(202)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Type','application/json' if init else 'text/event-stream')
                self.send_header('Mcp-Session-Id','session')
                self.end_headers()
                result={'protocolVersion':'2025-06-18'} if init else {'tools':[{'name':'echo'}]}
                body=json.dumps({'jsonrpc':'2.0','id':message['id'],'result':result})
                self.wfile.write((body if init else 'event: message\r\ndata: '+body+'\r\n\r\n').encode())
        server=http.server.HTTPServer(('127.0.0.1',0),Handler)
        print(server.server_port,flush=True)
        server.serve_forever()
        """#]
        fixture.standardOutput = pipe
        try fixture.run()
        defer { if fixture.isRunning { fixture.terminate() } }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let server = MCPServer(name: "HTTP", endpoint: "http://127.0.0.1:\(port)/mcp", token: "fixture")
        let result = try await CustomMCP(server).execute()
        #expect((result["tools"] as? [[String: String]])?.first?["name"] == "echo")
    }
}
