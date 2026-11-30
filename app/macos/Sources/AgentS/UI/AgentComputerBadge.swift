import AgentSCore
import SwiftUI

/// A fixed-size mark that stays visible when a long agent name truncates.
struct AgentComputerBadge: View {
    @Environment(\.colorScheme) private var colorScheme
    let platform: AgentComputerPlatform

    var body: some View {
        Group {
            switch platform {
            case .macOS:
                Image(systemName: "apple.logo").font(.system(size: 11, weight: .medium))
            case .windows:
                windowsMark
            case .linux:
                linuxMark
            case .cloud:
                Image(systemName: "cloud").font(.system(size: 10, weight: .semibold))
            }
        }
        .foregroundStyle(.secondary)
        .frame(width: 14, height: 14)
        .fixedSize()
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: platform.label))
        .help(platform.label)
    }

    private var windowsMark: some View {
        Grid(horizontalSpacing: 1, verticalSpacing: 1) {
            GridRow {
                Rectangle()
                Rectangle()
            }
            GridRow {
                Rectangle()
                Rectangle()
            }
        }
        .frame(width: 10, height: 10)
    }

    private var linuxMark: some View {
        Canvas { context, _ in
            // Tux's dark silhouette, white belly and yellow bill and feet.
            let silhouette = colorScheme == .dark ? Color(white: 0.45) : .black
            context.fill(Ellipse().path(in: CGRect(x: 3, y: 4, width: 8, height: 9)), with: .color(silhouette))
            context.fill(Ellipse().path(in: CGRect(x: 4, y: 1, width: 6, height: 7)), with: .color(silhouette))
            context.fill(Ellipse().path(in: CGRect(x: 4.5, y: 6, width: 5, height: 6)), with: .color(.white))
            context.fill(Ellipse().path(in: CGRect(x: 5.5, y: 4, width: 3, height: 2)), with: .color(.yellow))
            for x in [2.5, 7.5] {
                context.fill(Ellipse().path(in: CGRect(x: x, y: 11, width: 4, height: 2)), with: .color(.yellow))
            }
        }
        .frame(width: 14, height: 14)
    }
}
