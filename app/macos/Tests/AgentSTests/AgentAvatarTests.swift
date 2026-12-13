import AppKit
import SwiftUI
import Testing
import AgentSCore
@testable import AgentS

@MainActor
struct AgentAvatarTests {
    @Test(arguments: [0, 3], [ColorScheme.light, .dark])
    func rendersTheCodexLogoInTheHigherContrastColor(avatarColor: Int, colorScheme: ColorScheme) throws {
        var config = AgentConfig(name: "Reviewer", privacy: .thisMac, harness: .codex, provider: .ollama,
                                 ollamaModel: "", openRouterModel: "")
        config.avatarColor = avatarColor
        let renderer = ImageRenderer(content: AgentAvatar(config: config, size: 36)
            .environment(\.colorScheme, colorScheme))
        renderer.scale = 2
        let bitmap = NSBitmapImageRep(cgImage: try #require(renderer.cgImage))
        var blackPixels = 0
        var whitePixels = 0
        for y in 0..<bitmap.pixelsHigh {
            for x in 0..<bitmap.pixelsWide {
                guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB),
                      color.alphaComponent > 0.99 else { continue }
                let components = [color.redComponent, color.greenComponent, color.blueComponent]
                if components.allSatisfy({ $0 < 0.025 }) { blackPixels += 1 }
                if components.allSatisfy({ $0 > 0.97 }) { whitePixels += 1 }
            }
        }
        #expect((whitePixels > 100) == (avatarColor == 0))
        #expect((blackPixels > 100) == (avatarColor == 3))
    }

    @Test(arguments: [Harness.claudeCode, .deepSeek])
    func onlyClaudeRendersTheOrangeLogo(harness: Harness) throws {
        let config = AgentConfig(name: "Reviewer", privacy: .thisMac, harness: harness, provider: .ollama,
                                 ollamaModel: "", openRouterModel: "")
        let renderer = ImageRenderer(content: AgentAvatar(config: config, size: 36))
        renderer.scale = 2
        let bitmap = NSBitmapImageRep(cgImage: try #require(renderer.cgImage))
        var orangePixels = 0
        for y in 0..<bitmap.pixelsHigh {
            for x in 0..<bitmap.pixelsWide {
                guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                if color.redComponent > color.blueComponent + 0.25 { orangePixels += 1 }
            }
        }
        #expect((orangePixels > 100) == (harness == .claudeCode))
    }
}
