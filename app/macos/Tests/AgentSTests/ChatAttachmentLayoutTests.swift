import AppKit
import SwiftUI
import Testing
import AgentSCore
@testable import AgentS

@MainActor
struct ChatAttachmentLayoutTests {
    @Test(arguments: [true, false]) func messageImagesWrapAndReturnToTheSameRow(inGroup: Bool) throws {
        let message = TaskChatMessage(author: .user, text: "Compare these screenshots.",
                                      attachmentNames: ["Screenshot.png", "Screenshot.png"],
                                      attachmentPreviews: [try preview(.red), try preview(.blue)])
        let renderer = ImageRenderer(content: Fixture(message: message, width: 560, inGroup: inGroup))
        for width: CGFloat in [560, 330, 560] {
            renderer.content = Fixture(message: message, width: width, inGroup: inGroup)
            let image = try #require(renderer.cgImage)
            let bitmap = NSBitmapImageRep(cgImage: image)
            let (first, second) = previewBounds(in: bitmap)
            try #require(!first.isNull && !second.isNull)
            #expect(abs(second.maxX - width) <= 2)
            if width == 560 {
                #expect(first.minY == second.minY)
                let gap = second.minX - first.maxX
                #expect((6...12).contains(gap))
            } else {
                #expect(first.maxX == second.maxX)
                // Bitmap rows start at the top.
                #expect(first.maxY < second.minY)
            }
        }
    }

    @Test func aQuotedImageRendersInsideTheGroupReply() throws {
        let quote = TaskChatMessage(author: .user, text: "Compare this screenshot.",
                                    attachmentNames: ["Screenshot.png"], attachmentPreviews: [try preview(.red)])
        let reply = TaskChatMessage(author: .user, text: "Use this one.")
        let renderer = ImageRenderer(content: TaskChatMessageRow(
            message: reply, mentionFormatting: nil, quote: quote, revealOriginal: { _ in })
            .frame(width: 330))
        let bitmap = NSBitmapImageRep(cgImage: try #require(renderer.cgImage))
        let (thumbnail, _) = previewBounds(in: bitmap)
        #expect((18...24).contains(thumbnail.width))
        #expect((18...24).contains(thumbnail.height))
    }

    private func preview(_ color: NSColor) throws -> Data {
        let context = try #require(CGContext(data: nil, width: 200, height: 150, bitsPerComponent: 8,
                                             bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(color.cgColor)
        context.fill(CGRect(x: 0, y: 0, width: 200, height: 150))
        let image = try #require(context.makeImage())
        return try #require(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
    }

    private func previewBounds(in bitmap: NSBitmapImageRep) -> (CGRect, CGRect) {
        var red = CGRect.null
        var blue = CGRect.null
        for y in stride(from: 0, to: bitmap.pixelsHigh, by: 2) {
            for x in stride(from: 0, to: bitmap.pixelsWide, by: 2) {
                guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                let pixel = CGRect(x: x, y: y, width: 1, height: 1)
                if color.redComponent > 0.8 && color.greenComponent < 0.2 && color.blueComponent < 0.2 {
                    red = red.union(pixel)
                }
                if color.blueComponent > 0.8 && color.greenComponent < 0.2 && color.redComponent < 0.2 {
                    blue = blue.union(pixel)
                }
            }
        }
        return (red, blue)
    }

    private struct Fixture: View {
        let message: TaskChatMessage
        let width: CGFloat
        let inGroup: Bool

        var body: some View {
            Group {
                if inGroup {
                    TaskChatMessageRow(message: message, mentionFormatting: nil, quote: nil, revealOriginal: { _ in },
                                       attachmentURL: { URL(fileURLWithPath: "/tmp/screenshot-\($0).png") }, reply: {})
                } else {
                    ChatRow(item: ChatItem(id: "user", kind: .user, text: message.text,
                                           attachmentNames: message.attachmentNames,
                                           attachmentPreviews: message.attachmentPreviews))
                }
            }
            .frame(width: width)
            .background(.white)
        }
    }
}
