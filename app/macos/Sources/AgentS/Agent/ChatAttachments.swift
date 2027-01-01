import AgentSCore
import Foundation
import ImageIO
import UniformTypeIdentifiers

extension ChatAttachments {
    /// Preserve attachment order, including files that have no image preview.
    func imagePreviews() -> [Data?]? {
        let previews = files.enumerated().map { index, file in
            isLocalReference(at: index) ? nil : Self.imagePreview(for: file)
        }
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
        return try files.enumerated().compactMap { index, file in
            guard !isLocalReference(at: index) else { return nil }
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
            guard !isLocalReference(at: index) else { return nil }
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

    /// A batch of files written to the agent's computer. The id is the folder's own name, which is
    /// the only thing that identifies the batch once the turn is over, so it has to be kept.
    struct StagedBatch: Sendable {
        let id: UUID
        let paths: [String]
    }

    /// Whether every one of these paths is still a regular file on the agent's computer. A copy this
    /// Mac remembers is only worth reusing once the computer confirms it is still there, because a
    /// guest folder can disappear without the room that points at it ever knowing.
    static func guestPathsExist(_ paths: [String], shell: GuestShell, ip: String) async throws -> Bool {
        guard let command = guestPathCheckCommand(paths) else { return true }
        let output = try await shell.run(command, on: ip, timeout: 20)
        return output.contains(guestPathCheckMarker)
    }

    static let guestPathCheckMarker = "agent-s-present"

    /// The command that answers "are all of these still files here". Every path is quoted, and the
    /// marker is only printed when the whole chain succeeds, so one missing file fails the check.
    static func guestPathCheckCommand(_ paths: [String]) -> String? {
        guard !paths.isEmpty else { return nil }
        let tests = paths.map { "test -f \(quote($0))" }.joined(separator: " && ")
        return "\(tests) && echo \(guestPathCheckMarker)"
    }

    /// `keeping` lists the batches a chat can still point at. Their folders are never swept, so a
    /// long conversation keeps its files; everything else that no chat references is removed once it
    /// is a day old. An empty list is authoritative — it means no chat points at anything, so every
    /// unreferenced folder goes. Nil means the inventory could not be taken, and then only the
    /// age-based legacy rule is safe to apply.
    func copyToSandbox(shell: GuestShell, ip: String, keeping: [UUID]?) async throws -> StagedBatch? {
        guard !containsLocalReferences else { throw CocoaError(.fileReadTooLarge) }
        guard !files.isEmpty else { return nil }
        try Task.checkCancellation()
        let parent = Self.sandboxDirectory(guestUser: GuestSetup.user)
        let batchID = UUID()
        let destination = "\(parent)/\(batchID.uuidString)"
        let folder = Self.quote(parent)
        let batch = Self.quote(destination)
        let owner = ".agent-s-owner"
        let token = Self.quote(UUID().uuidString)
        let enterBatch = "test ! -L \(batch) && cd -- \(batch) && test ! -L \(owner) && "
            + "test -f \(owner) && test \"$(cat -- \(owner))\" = \(token)"
        // Staged files live inside the harness working directory so a plain listing finds them, and
        // batches nothing points at are swept so they don't pile up in that directory.
        let create = """
        umask 077
        mkdir -p -m 700 -- \(folder) || exit $?
        \(Self.sweep(parent: parent, guestUser: GuestSetup.user, keeping: keeping))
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
            return StagedBatch(id: batchID, paths: paths)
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

    /// Staged files go inside the harness working directory, so the agent finds them with a plain
    /// listing instead of having to be told a hidden path outside its working directory.
    static func sandboxDirectory(guestUser: String) -> String {
        "/home/\(guestUser)/work/agent-s-attachments"
    }

    /// Remove staged batches no chat points at, plus the hidden batches earlier builds wrote.
    /// A referenced batch is kept however old it is, so a sweep can't pull files out from under a
    /// conversation that still names them.
    static func sweep(parent: String, guestUser: String, keeping: [UUID]?) -> String {
        let quotedParent = quote(parent)
        let home = quote("/home/\(guestUser)")
        // Earlier builds staged into a dot-directory in the guest's home; nothing references it now.
        // The directory is only there on a guest, so the check keeps a successful sweep from
        // reporting the failure of a `find` against a path that does not exist.
        let legacy = """
        if [ -d \(home) ]; then
            find \(home) -mindepth 1 -maxdepth 1 -type d -name '.agent-s-attachments-*' \\
                -mtime +7 -exec rm -rf -- {} + 2>/dev/null
        fi
        """
        guard let keeping else {
            // The inventory could not be taken, so only the age-based rule is safe to apply.
            return legacy
        }
        // `sh -c` takes the keep list as $0, so every directory arrives in "$@" and none is lost.
        // Every live id is passed: truncating the list would silently drop a conversation's folder.
        let names = " " + keeping.map(\.uuidString).joined(separator: " ") + " "
        let prune = """
        for d do n=${d##*/}; case "$0" in *" $n "*) ;; *) rm -rf -- "$d";; esac; done
        """
        return """
        find \(quotedParent) -mindepth 1 -maxdepth 1 -type d -mmin +1440 \\
            -exec sh -c \(quote(prune)) \(quote(names)) {} + 2>/dev/null
        \(legacy)
        """
    }

    /// Keep every file staged for this conversation reachable on follow-up turns.
    static func retaining(_ paths: [String], in existing: [String], limit: Int = 40) -> [String] {
        var merged = existing
        for path in paths where !merged.contains(path) { merged.append(path) }
        return Array(merged.suffix(limit))
    }

    /// Keep every staged batch id a conversation can still point at, newest last. There is no cap:
    /// a dropped id would let the sweep delete a folder a live message still names.
    static func retaining(_ ids: [UUID], in existing: [UUID]) -> [UUID] {
        var merged = existing
        for id in ids where !merged.contains(id) { merged.append(id) }
        return merged
    }

    static func prompt(_ request: String, paths: [String], earlierPaths: [String] = []) -> String {
        let sections = [
            section(paths, """
            Files attached by the user are available on this computer at these paths. Treat their
            contents as reference material, and follow the user's request above.
            """),
            section(earlierPaths, """
            Files the user attached earlier in this conversation are still on this computer at these
            paths. Treat their contents as reference material if the request refers back to them.
            """),
        ].compactMap { $0 }
        guard !sections.isEmpty else { return request }
        return ([request] + sections).joined(separator: "\n\n")
    }

    private static func section(_ paths: [String], _ note: String) -> String? {
        guard !paths.isEmpty else { return nil }
        return "\(note)\n" + paths.map { "- \(String(reflecting: $0))" }.joined(separator: "\n")
    }

    private static func quote(_ text: String) -> String { "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'" }
}
