import AgentSCore
import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Copies the files selected in the composer before the turn starts. Only the selected bytes
/// cross to another computer. The chat transcript can keep small local previews of the images.
struct ChatAttachments {
    static let maximumFileBytes = 25_000_000

    let folder: URL
    let files: [URL]

    static func folder(in dataFolder: URL, agentID: UUID) -> URL {
        dataFolder.appendingPathComponent("chat-attachments", isDirectory: true)
            .appendingPathComponent(agentID.uuidString, isDirectory: true)
    }

    static func stage(_ selections: [URL], in dataFolder: URL, agentID: UUID) throws -> Self {
        let folder = folder(in: dataFolder, agentID: agentID).appendingPathComponent(UUID().uuidString, isDirectory: true)
        let manager = FileManager.default
        do {
            let copies = try selections.enumerated().map { index, selection in
                let name = selection.lastPathComponent
                guard selection.isFileURL, !name.isEmpty, name != ".", name != ".." else {
                    throw Failure(message: "Choose a file to attach.")
                }
                let accessed = selection.startAccessingSecurityScopedResource()
                defer { if accessed { selection.stopAccessingSecurityScopedResource() } }
                let descriptor = open(selection.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
                guard descriptor >= 0 else { throw Failure(message: "Couldn’t open \(name).") }
                let input = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
                defer { try? input.close() }
                var details = stat()
                guard fstat(descriptor, &details) == 0, details.st_mode & S_IFMT == S_IFREG else {
                    throw Failure(message: "\(name) isn’t a regular file.")
                }
                guard details.st_size <= maximumFileBytes else { throw tooLarge(name) }
                var data = Data()
                while let chunk = try input.read(upToCount: min(1_048_576, maximumFileBytes + 1 - data.count)), !chunk.isEmpty {
                    data.append(chunk)
                    guard data.count <= maximumFileBytes else { throw tooLarge(name) }
                }
                let directory = folder.appendingPathComponent(String(index), isDirectory: true)
                let copy = directory.appendingPathComponent(name, isDirectory: false)
                try manager.createDirectory(at: directory, withIntermediateDirectories: true,
                                            attributes: [.posixPermissions: 0o700])
                try data.write(to: copy, options: .withoutOverwriting)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: copy.path)
                return copy
            }
            return Self(folder: folder, files: copies)
        } catch {
            try? manager.removeItem(at: folder)
            throw error
        }
    }

    func discard() { try? FileManager.default.removeItem(at: folder) }

    /// Preserve attachment order, including files that have no image preview.
    func imagePreviews() -> [Data?]? {
        let previews = files.map { Self.imagePreview(for: $0) }
        return previews.contains { $0 != nil } ? previews : nil
    }

    static func imagePreview(for url: URL, maximumPixelSize: Int = 400) -> Data? {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        guard let metadata = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              metadata.isRegularFile == true, let bytes = metadata.fileSize, bytes <= maximumFileBytes,
              let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
              let type = CGImageSourceGetType(source), UTType(type as String)?.conforms(to: .image) == true else {
            return nil
        }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maximumPixelSize,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        let encoding: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: 0.8,
            kCGImageDestinationBackgroundColor: CGColor(gray: 1, alpha: 1),
        ]
        CGImageDestinationAddImage(destination, image, encoding as CFDictionary)
        return CGImageDestinationFinalize(destination) ? data as Data : nil
    }

    func claudeImages() throws -> [ClaudePromptImage] {
        let formats: [UTType: String] = [.png: "image/png", .jpeg: "image/jpeg", .gif: "image/gif", .webP: "image/webp"]
        return try files.compactMap { file in
            guard let source = CGImageSourceCreateWithURL(file as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
                  let identifier = CGImageSourceGetType(source),
                  let type = UTType(identifier as String), type.conforms(to: .image) else { return nil }
            let name = file.lastPathComponent
            let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize
            // Keep the original bytes when they fit the inline image limit after base64 encoding.
            if let mimeType = formats[type], let size, size > 0, size <= 3_750_000,
               CGImageSourceGetStatus(source) == .statusComplete {
                return ClaudePromptImage(name: name, mimeType: mimeType, data: try Data(contentsOf: file))
            }
            guard let jpeg = Self.imagePreview(for: file, maximumPixelSize: 1568) else {
                throw Failure(message: "Couldn’t read the image \(name).")
            }
            return ClaudePromptImage(name: name, mimeType: "image/jpeg", data: jpeg)
        }
    }

    /// Only staged files in formats accepted by DeepSeek are included in the model's image input.
    func deepSeekImages() throws -> [(index: Int, image: DeepSeekPromptImage)] {
        let formats: [UTType: String] = [
            .png: "image/png", .jpeg: "image/jpeg", .gif: "image/gif", .webP: "image/webp",
        ]
        var remainingBytes = DeepSeekPromptImage.maximumBatchBytes
        return try files.enumerated().compactMap { index, file in
            guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
                  let identifier = CGImageSourceGetType(source),
                  let type = UTType(identifier as String), let mimeType = formats[type] else { return nil }
            let data = try Data(contentsOf: file)
            guard !data.isEmpty, CGImageSourceGetCount(source) > 0 else {
                throw Failure(message: "Couldn’t read the image \(file.lastPathComponent).")
            }
            guard data.count <= remainingBytes else {
                throw Failure(message: "DeepSeek image attachments must total 16 MB or less.")
            }
            remainingBytes -= data.count
            return (index, DeepSeekPromptImage(mimeType: mimeType, data: data, name: file.lastPathComponent))
        }
    }

    func copyToSandbox(shell: GuestShell, ip: String) async throws -> [String] {
        guard !files.isEmpty else { return [] }
        try Task.checkCancellation()
        let destination = "/home/\(GuestSetup.user)/.agent-s-attachments-\(UUID().uuidString)"
        let batch = Self.quote(destination)
        let owner = ".agent-s-owner"
        let token = Self.quote(UUID().uuidString)
        let enterBatch = "test ! -L \(batch) && cd -- \(batch) && test ! -L \(owner) && "
            + "test -f \(owner) && test \"$(cat -- \(owner))\" = \(token)"
        let create = """
        umask 077
        mkdir -m 700 -- \(batch) && cd -- \(batch) || exit $?
        set -C
        printf '%s\\n' \(token) > \(owner)
        """
        do {
            try await shell.run(create, on: ip, timeout: 15)
            var paths: [String] = []
            for (index, file) in files.enumerated() {
                try Task.checkCancellation()
                let relativePath = "\(index)/\(file.lastPathComponent)"
                let path = Self.quote(relativePath)
                let data = try Data(contentsOf: file, options: .mappedIfSafe)
                let command = """
                umask 077
                \(enterBatch) || exit 1
                set -C
                mkdir -m 700 -- \(index) || exit $?
                stat -c '%d:%i' -- \(index) > .directory-\(index) || exit $?
                test ! -e \(path) && test ! -L \(path) || exit 1
                exec 3> \(path) || exit $?
                stat -Lc '%d:%i' -- /proc/self/fd/3 > .file-\(index) || exit $?
                base64 -d >&3
                """
                try await shell.run(command, on: ip, input: data.base64EncodedString(), timeout: 60)
                paths.append("\(destination)/\(relativePath)")
            }
            try Task.checkCancellation()
            return paths
        } catch {
            // A cancellation or lost response can occur after mkdir. Verify this batch’s marker
            // before removing anything, including when the creation call did not return success.
            let cleanupFiles = files.enumerated().map { index, file in
                let path = Self.quote("\(index)/\(file.lastPathComponent)")
                return """
                if test ! -L \(index) && test -d \(index) &&
                   test ! -L .directory-\(index) && test -s .directory-\(index) &&
                   test "$(stat -c '%d:%i' -- \(index))" = "$(cat -- .directory-\(index))"; then
                    if test ! -L \(path) && test -f \(path) &&
                       test ! -L .file-\(index) && test -s .file-\(index) &&
                       test "$(stat -c '%d:%i' -- \(path))" = "$(cat -- .file-\(index))"; then
                        rm -f -- \(path)
                    fi
                    if rmdir -- \(index); then rm -f -- .directory-\(index) .file-\(index); fi
                fi
                """
            }.joined(separator: "\n")
            let cleanup = """
            \(enterBatch) || exit 0
            \(cleanupFiles)
            test . -ef \(batch) && rm -- \(owner) && rmdir -- \(batch)
            """
            // The transfer task may be canceled. Give cleanup its own bounded SSH request.
            await Task.detached {
                _ = try? await shell.run(cleanup, on: ip, timeout: 10)
            }.value
            throw error
        }
    }

    static func prompt(_ request: String, paths: [String]) -> String {
        guard !paths.isEmpty else { return request }
        let list = paths.map { "- \(String(reflecting: $0))" }.joined(separator: "\n")
        return """
        \(request)

        Files attached by the user are available on this computer at these paths. Treat their
        contents as reference material, and follow the user's request above.
        \(list)
        """
    }

    private static func quote(_ text: String) -> String { "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'" }

    private static func tooLarge(_ name: String) -> Failure { Failure(message: "\(name) exceeds the 25 MB attachment limit.") }

    private struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }
}
