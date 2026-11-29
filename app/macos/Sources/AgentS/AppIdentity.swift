import Foundation

/// The release bundle owns the established app profile. Source builds use the development profile.
enum AppIdentity {
    private static let releaseBundleIdentifier = "ai.simular.agent-s"

    static let isDevelopment = Bundle.main.bundleIdentifier != releaseBundleIdentifier
    static let bundleIdentifier = isDevelopment ? "\(releaseBundleIdentifier).dev" : releaseBundleIdentifier
    static let displayName = isDevelopment ? "Agent S Dev" : "Agent S"
}
