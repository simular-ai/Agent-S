import AgentSCore
import SwiftUI

/// Product marks from the Sai desktop app and Simular Box portal.
struct CloudHandoffLogo: View {
    let computer: CloudComputer

    var body: some View {
        let isSai = computer == .sai
        let dimension: CGFloat = isSai ? 256 : 88
        let size: CGFloat = 40
        let scale = size / dimension
        let background = isSai ? Color(red: 22 / 255, green: 211 / 255, blue: 66 / 255)
                               : Color(red: 198 / 255, green: 1, blue: 0)
        let foreground = isSai ? Color.white : Color(red: 30 / 255, green: 58 / 255, blue: 38 / 255)
        RoundedRectangle(cornerRadius: (isSai ? 40 : 14) * scale)
            .fill(background)
            .frame(width: size, height: size)
            .overlay {
                (isSai ? Self.saiMark : Self.boxMark)
                    .applying(CGAffineTransform(scaleX: scale, y: scale))
                    .fill(foreground)
            }
            .accessibilityHidden(true)
    }

    private static let saiMark = Path { path in
        path.move(to: CGPoint(x: 137.612, y: 182.421))
        path.addCurve(to: CGPoint(x: 127.938, y: 192),
                      control1: CGPoint(x: 137.612, y: 187.711), control2: CGPoint(x: 133.281, y: 192))
        path.addCurve(to: CGPoint(x: 118.263, y: 182.421),
                      control1: CGPoint(x: 122.595, y: 192), control2: CGPoint(x: 118.263, y: 187.711))
        path.addLine(to: CGPoint(x: 118.263, y: 73.5792))
        path.addCurve(to: CGPoint(x: 127.938, y: 64),
                      control1: CGPoint(x: 118.263, y: 68.2887), control2: CGPoint(x: 122.595, y: 64))
        path.addCurve(to: CGPoint(x: 137.612, y: 73.5792),
                      control1: CGPoint(x: 133.281, y: 64), control2: CGPoint(x: 137.612, y: 68.2887))
        path.addLine(to: CGPoint(x: 137.612, y: 182.421))
        path.closeSubpath()

        path.move(to: CGPoint(x: 215.611, y: 66.7453))
        path.addCurve(to: CGPoint(x: 229.135, y: 66.8665),
                      control1: CGPoint(x: 219.379, y: 63.0381), control2: CGPoint(x: 225.434, y: 63.0923))
        path.addCurve(to: CGPoint(x: 229.014, y: 80.4129),
                      control1: CGPoint(x: 232.836, y: 70.6407), control2: CGPoint(x: 232.782, y: 76.7056))
        path.addLine(to: CGPoint(x: 187.212, y: 120.487))
        path.addCurve(to: CGPoint(x: 181.938, y: 127.396),
                      control1: CGPoint(x: 187.212, y: 120.487), control2: CGPoint(x: 181.938, y: 125.364))
        path.addCurve(to: CGPoint(x: 187.212, y: 134.71),
                      control1: CGPoint(x: 181.938, y: 129.427), control2: CGPoint(x: 186.806, y: 134.307))
        path.addCurve(to: CGPoint(x: 229.083, y: 175.656),
                      control1: CGPoint(x: 187.618, y: 135.114), control2: CGPoint(x: 229.083, y: 175.656))
        path.addCurve(to: CGPoint(x: 229.066, y: 189.203),
                      control1: CGPoint(x: 232.813, y: 179.402), control2: CGPoint(x: 232.806, y: 185.467))
        path.addCurve(to: CGPoint(x: 215.541, y: 189.186),
                      control1: CGPoint(x: 225.327, y: 192.939), control2: CGPoint(x: 219.271, y: 192.931))
        path.addLine(to: CGPoint(x: 165.708, y: 138.368))
        path.addCurve(to: CGPoint(x: 160.434, y: 127.396),
                      control1: CGPoint(x: 163.908, y: 136.56), control2: CGPoint(x: 160.434, y: 133.61))
        path.addCurve(to: CGPoint(x: 165.708, y: 116.017),
                      control1: CGPoint(x: 160.434, y: 121.181), control2: CGPoint(x: 163.89, y: 117.806))
        path.addLine(to: CGPoint(x: 215.611, y: 66.7453))
        path.closeSubpath()

        path.move(to: CGPoint(x: 40.2654, y: 66.7453))
        path.addCurve(to: CGPoint(x: 26.7409, y: 66.8665),
                      control1: CGPoint(x: 36.4973, y: 63.0381), control2: CGPoint(x: 30.4422, y: 63.0923))
        path.addCurve(to: CGPoint(x: 26.8619, y: 80.4129),
                      control1: CGPoint(x: 23.0397, y: 70.6407), control2: CGPoint(x: 23.0939, y: 76.7056))
        path.addLine(to: CGPoint(x: 68.664, y: 120.487))
        path.addCurve(to: CGPoint(x: 73.9384, y: 127.396),
                      control1: CGPoint(x: 68.664, y: 120.487), control2: CGPoint(x: 73.9384, y: 125.364))
        path.addCurve(to: CGPoint(x: 68.664, y: 134.71),
                      control1: CGPoint(x: 73.9384, y: 129.427), control2: CGPoint(x: 69.0698, y: 134.307))
        path.addCurve(to: CGPoint(x: 26.7926, y: 175.656),
                      control1: CGPoint(x: 68.2582, y: 135.114), control2: CGPoint(x: 26.7926, y: 175.656))
        path.addCurve(to: CGPoint(x: 26.8097, y: 189.203),
                      control1: CGPoint(x: 23.0625, y: 179.402), control2: CGPoint(x: 23.0701, y: 185.467))
        path.addCurve(to: CGPoint(x: 40.3347, y: 189.186),
                      control1: CGPoint(x: 30.5493, y: 192.939), control2: CGPoint(x: 36.6046, y: 192.931))
        path.addLine(to: CGPoint(x: 90.1675, y: 138.368))
        path.addCurve(to: CGPoint(x: 95.4419, y: 127.396),
                      control1: CGPoint(x: 91.9677, y: 136.56), control2: CGPoint(x: 95.4419, y: 133.61))
        path.addCurve(to: CGPoint(x: 90.1675, y: 116.017),
                      control1: CGPoint(x: 95.4419, y: 121.181), control2: CGPoint(x: 91.9861, y: 117.806))
        path.addLine(to: CGPoint(x: 40.2654, y: 66.7453))
        path.closeSubpath()
    }

    private static let boxMark = Path { path in
        path.move(to: CGPoint(x: 11, y: 32.4054))
        path.addLine(to: CGPoint(x: 11, y: 14.1216))
        path.addCurve(to: CGPoint(x: 14.1216, y: 11),
                      control1: CGPoint(x: 11, y: 12.0405), control2: CGPoint(x: 12.0405, y: 11))
        path.addLine(to: CGPoint(x: 32.4054, y: 11))
        path.addLine(to: CGPoint(x: 32.4054, y: 17.2432))
        path.addLine(to: CGPoint(x: 17.2432, y: 17.2432))
        path.addLine(to: CGPoint(x: 17.2432, y: 32.4054))
        path.addLine(to: CGPoint(x: 11, y: 32.4054))
        path.closeSubpath()
        path.move(to: CGPoint(x: 77, y: 32.4054))
        path.addLine(to: CGPoint(x: 77, y: 14.1216))
        path.addCurve(to: CGPoint(x: 73.8784, y: 11),
                      control1: CGPoint(x: 77, y: 12.0405), control2: CGPoint(x: 75.9595, y: 11))
        path.addLine(to: CGPoint(x: 55.5946, y: 11))
        path.addLine(to: CGPoint(x: 55.5946, y: 17.2432))
        path.addLine(to: CGPoint(x: 70.7568, y: 17.2432))
        path.addLine(to: CGPoint(x: 70.7568, y: 32.4054))
        path.addLine(to: CGPoint(x: 77, y: 32.4054))
        path.closeSubpath()
        path.move(to: CGPoint(x: 77, y: 55.5946))
        path.addLine(to: CGPoint(x: 77, y: 73.8784))
        path.addCurve(to: CGPoint(x: 73.8784, y: 77),
                      control1: CGPoint(x: 77, y: 75.9595), control2: CGPoint(x: 75.9595, y: 77))
        path.addLine(to: CGPoint(x: 55.5946, y: 77))
        path.addLine(to: CGPoint(x: 55.5946, y: 70.7568))
        path.addLine(to: CGPoint(x: 70.7568, y: 70.7568))
        path.addLine(to: CGPoint(x: 70.7568, y: 55.5946))
        path.addLine(to: CGPoint(x: 77, y: 55.5946))
        path.closeSubpath()
        path.move(to: CGPoint(x: 11, y: 55.5946))
        path.addLine(to: CGPoint(x: 11, y: 73.8784))
        path.addCurve(to: CGPoint(x: 14.1216, y: 77),
                      control1: CGPoint(x: 11, y: 75.9595), control2: CGPoint(x: 12.0405, y: 77))
        path.addLine(to: CGPoint(x: 32.4054, y: 77))
        path.addLine(to: CGPoint(x: 32.4054, y: 70.7568))
        path.addLine(to: CGPoint(x: 17.2432, y: 70.7568))
        path.addLine(to: CGPoint(x: 17.2432, y: 55.5946))
        path.addLine(to: CGPoint(x: 11, y: 55.5946))
        path.closeSubpath()

        path.move(to: CGPoint(x: 30.6553, y: 27))
        path.addLine(to: CGPoint(x: 35.0913, y: 27))
        path.addCurve(to: CGPoint(x: 36.2618, y: 27.4862),
                      control1: CGPoint(x: 35.5303, y: 27), control2: CGPoint(x: 35.9513, y: 27.1749))
        path.addCurve(to: CGPoint(x: 36.7466, y: 28.6602),
                      control1: CGPoint(x: 36.5722, y: 27.7976), control2: CGPoint(x: 36.7466, y: 28.2199))
        path.addLine(to: CGPoint(x: 36.7466, y: 42.3398))
        path.addCurve(to: CGPoint(x: 36.2618, y: 43.5138),
                      control1: CGPoint(x: 36.7466, y: 42.7801), control2: CGPoint(x: 36.5722, y: 43.2024))
        path.addCurve(to: CGPoint(x: 35.0913, y: 44),
                      control1: CGPoint(x: 35.9513, y: 43.8251), control2: CGPoint(x: 35.5303, y: 44))
        path.addLine(to: CGPoint(x: 30.6553, y: 44))
        path.addCurve(to: CGPoint(x: 29.4848, y: 43.5138),
                      control1: CGPoint(x: 30.2163, y: 44), control2: CGPoint(x: 29.7952, y: 43.8251))
        path.addCurve(to: CGPoint(x: 29, y: 42.3398),
                      control1: CGPoint(x: 29.1744, y: 43.2024), control2: CGPoint(x: 29, y: 42.7801))
        path.addLine(to: CGPoint(x: 29, y: 28.6602))
        path.addCurve(to: CGPoint(x: 29.4848, y: 27.4862),
                      control1: CGPoint(x: 29, y: 28.2199), control2: CGPoint(x: 29.1744, y: 27.7976))
        path.addCurve(to: CGPoint(x: 30.6553, y: 27),
                      control1: CGPoint(x: 29.7952, y: 27.1749), control2: CGPoint(x: 30.2163, y: 27))
        path.closeSubpath()
        path.move(to: CGPoint(x: 51.9087, y: 27))
        path.addLine(to: CGPoint(x: 56.3447, y: 27))
        path.addCurve(to: CGPoint(x: 57.5152, y: 27.4862),
                      control1: CGPoint(x: 56.7837, y: 27), control2: CGPoint(x: 57.2048, y: 27.1749))
        path.addCurve(to: CGPoint(x: 58, y: 28.6602),
                      control1: CGPoint(x: 57.8256, y: 27.7976), control2: CGPoint(x: 58, y: 28.2199))
        path.addLine(to: CGPoint(x: 58, y: 42.3398))
        path.addCurve(to: CGPoint(x: 57.5152, y: 43.5138),
                      control1: CGPoint(x: 58, y: 42.7801), control2: CGPoint(x: 57.8256, y: 43.2024))
        path.addCurve(to: CGPoint(x: 56.3447, y: 44),
                      control1: CGPoint(x: 57.2048, y: 43.8251), control2: CGPoint(x: 56.7837, y: 44))
        path.addLine(to: CGPoint(x: 51.9087, y: 44))
        path.addCurve(to: CGPoint(x: 50.7382, y: 43.5138),
                      control1: CGPoint(x: 51.4697, y: 44), control2: CGPoint(x: 51.0487, y: 43.8251))
        path.addCurve(to: CGPoint(x: 50.2534, y: 42.3398),
                      control1: CGPoint(x: 50.4278, y: 43.2024), control2: CGPoint(x: 50.2534, y: 42.7801))
        path.addLine(to: CGPoint(x: 50.2534, y: 28.6602))
        path.addCurve(to: CGPoint(x: 50.7382, y: 27.4862),
                      control1: CGPoint(x: 50.2534, y: 28.2199), control2: CGPoint(x: 50.4278, y: 27.7976))
        path.addCurve(to: CGPoint(x: 51.9087, y: 27),
                      control1: CGPoint(x: 51.0487, y: 27.1749), control2: CGPoint(x: 51.4697, y: 27))
        path.closeSubpath()
    }

}
