import Foundation

/// The folder the user selected for Codex's native workspace. A saved grant never follows a new symlink.
public enum CodexWorkspace {
    public static func select(_ folder: URL) throws -> URL {
        guard folder.isFileURL else { throw Failure.invalidFolder }
        let directory = folder.standardizedFileURL.resolvingSymlinksInPath()
        let files = FileManager.default
        let home = files.homeDirectoryForCurrentUser.resolvingSymlinksInPath().path
        guard directory.path != "/", directory.path != home else { throw Failure.chooseProject }
        guard !directory.path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains),
              let values = try? directory.resourceValues(forKeys: [.isDirectoryKey]), values.isDirectory == true,
              files.isReadableFile(atPath: directory.path), files.isWritableFile(atPath: directory.path) else {
            throw Failure.invalidFolder
        }
        return directory
    }

    public static func verify(_ path: String) throws -> URL {
        guard path.hasPrefix("/") else { throw Failure.unavailable }
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        guard let directory = try? select(folder), directory.path == path else { throw Failure.unavailable }
        return directory
    }

    private enum Failure: LocalizedError {
        case chooseProject, invalidFolder, unavailable

        var errorDescription: String? {
            switch self {
            case .chooseProject: "Choose a project folder."
            case .invalidFolder: "Choose an existing folder you can read and write."
            case .unavailable: "The Codex workspace is unavailable. Choose the folder again in Agent Settings."
            }
        }
    }
}
