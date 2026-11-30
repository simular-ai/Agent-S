import AgentSCore
import Testing

@Suite("Agent computer platform badges")
struct AgentComputerPlatformTests {
    @Test func distinguishesLocalMacSandboxAndBox() {
        #expect(AgentComputerPlatform(location: .thisMac, cloudComputer: nil) == .macOS)
        #expect(AgentComputerPlatform(location: .linuxVM, cloudComputer: nil) == .linux)
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .box) == .linux)
    }

    @Test func usesTheSelectedSaiComputersReportedOS() {
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .sai, reportedOS: "windows") == .windows)
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .sai, reportedOS: "macOS") == .macOS)
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .sai, reportedOS: "linux") == .linux)
    }

    @Test func fallsBackToACloudBadgeWhenTheOSIsUnknown() {
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .sai) == .cloud)
        #expect(AgentComputerPlatform(location: .cloud, cloudComputer: .sai, reportedOS: "unsupported") == .cloud)
    }
}
