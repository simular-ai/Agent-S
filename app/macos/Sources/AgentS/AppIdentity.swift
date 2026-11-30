import Foundation

/// The release bundle owns the established app profile. Source builds use the development profile.
enum AppIdentity {
    private static let releaseBundleIdentifier = "ai.simular.agent-s"

    static let isDevelopment = Bundle.main.bundleIdentifier != releaseBundleIdentifier
    static let bundleIdentifier = isDevelopment ? "\(releaseBundleIdentifier).dev" : releaseBundleIdentifier
    /// The bundle name decides the Keychain and app-data namespaces, so a copy renamed for
    /// an isolated test run keeps its own profile instead of sharing the development one.
    static let displayName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
        .flatMap { $0.isEmpty ? nil : $0 } ?? (isDevelopment ? "Agent S Dev" : "Agent S")
}
