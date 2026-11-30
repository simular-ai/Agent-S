import AppKit
import AgentSCore
import SwiftUI
import UniformTypeIdentifiers

/// The sandbox's files, beside the chat: browse, preview, upload by choosing or dropping, and save
/// a copy to this Mac. The shared folder works while the sandbox is off; its own files need it on.
struct FilesPanel: View {
    @EnvironmentObject private var model: AppModel
    @StateObject private var drive = SandboxDrive()
    @State private var selectingFiles = false
    @State private var previewEntry: SandboxEntry?
    @State private var isDropTarget = false

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            content
        }
        .background(Theme.canvas)
        .overlay {
            if isDropTarget {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(Theme.accent, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                    .padding(8)
                    .allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            Task { await drive.upload(urls) }
            return true
        } isTargeted: { isDropTarget = $0 }
        .fileImporter(isPresented: $selectingFiles, allowedContentTypes: [.data],
                      allowsMultipleSelection: true) { result in
            guard case let .success(urls) = result else { return }
            Task { await drive.upload(urls) }
        }
        .sheet(item: $previewEntry) { entry in
            FilePreviewSheet(entry: entry, drive: drive)
        }
        .task {
            drive.model = model
            await drive.reload()
        }
        .onChange(of: model.guestIP) { _, _ in Task { await drive.reload() } }
        .onChange(of: model.phase) { _, _ in Task { await drive.reload() } }
    }

    // MARK: - Header

    private var toolbar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Picker("Folder", selection: Binding(get: { drive.source },
                                                   set: { choice in Task { await drive.show(choice) } })) {
                    ForEach(SandboxDriveSource.allCases) { source in
                        Text(source.title).tag(source)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(maxWidth: 210)
                .help("Switch between the folder this Mac shares and the sandbox’s own files")
                CircleButton(systemImage: "chevron.up", help: "Enclosing folder") {
                    Task { await drive.up() }
                }
                .disabled(drive.path.isEmpty)
                CircleButton(systemImage: "arrow.clockwise", help: "Refresh") {
                    Task { await drive.reload() }
                }
                Spacer(minLength: 4)
                CircleButton(systemImage: "square.and.arrow.down", help: saveHelp) {
                    Task { await saveSelectedOrFolder() }
                }
                CircleButton(systemImage: "square.and.arrow.up", help: "Upload files to this folder") {
                    selectingFiles = true
                }
                .disabled(!drive.canWrite)
            }
            HStack(spacing: 6) {
                pathBar
                Spacer(minLength: 4)
                if let activity = drive.activity {
                    ProgressView().controlSize(.small).scaleEffect(0.7)
                    Text(activity).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    private var saveHelp: String {
        drive.source == .shared ? "Show this folder in Finder" : "Save this folder’s files to Downloads"
    }

    private var pathBar: some View {
        HStack(spacing: 2) {
            Button(drive.root) { Task { await drive.jump(to: []) } }
                .buttonStyle(.plain)
                .help("Back to \(drive.root)")
            ForEach(Array(drive.path.enumerated()), id: \.offset) { index, component in
                Text("/").foregroundStyle(.tertiary)
                Button(component) { Task { await drive.jump(to: Array(drive.path.prefix(index + 1))) } }
                    .buttonStyle(.plain)
            }
        }
        .font(.system(.caption, design: .monospaced))
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .truncationMode(.middle)
    }

    // MARK: - Contents

    @ViewBuilder private var content: some View {
        if drive.needsSandbox, !drive.canWrite {
            ContentUnavailableView {
                Label("The computer is off", systemImage: "externaldrive")
            } description: {
                Text("The sandbox’s own files are read while it is running. Its shared folder is available now.")
            } actions: {
                Button("Show the shared folder") { Task { await drive.show(.shared) } }
                    .buttonStyle(.bordered)
            }
        } else if drive.loading, drive.entries.isEmpty {
            ProgressView("Reading \(drive.displayedPath)…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if drive.entries.isEmpty {
            emptyFolder
        } else {
            VStack(spacing: 0) {
                errorBanner
                list
            }
        }
    }

    private var emptyFolder: some View {
        VStack(spacing: 0) {
            errorBanner
            ContentUnavailableView {
                Label("This folder is empty", systemImage: "folder")
            } description: {
                Text(drive.canWrite
                     ? "Drop files here, or use the upload button, to put them in the sandbox."
                     : "The sandbox is off, so its own files can’t be read.")
            }
            .frame(maxHeight: .infinity)
        }
    }

    @ViewBuilder private var errorBanner: some View {
        if let message = drive.error {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                Text(message).font(.callout).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 4)
                Button("Dismiss") { drive.error = nil }
                    .buttonStyle(.borderless)
                    .font(.callout)
            }
            .padding(10)
            .background(Color.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            .padding(.horizontal, 16)
            .padding(.top, 8)
        }
    }

    private var list: some View {
        ScrollView {
            LazyVStack(spacing: 0) {
                ForEach(drive.entries) { entry in
                    FileRow(entry: entry, drive: drive) { open(entry) }
                }
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func open(_ entry: SandboxEntry) {
        if entry.isDirectory {
            Task { await drive.open(entry) }
        } else {
            previewEntry = entry
        }
    }

    /// Saves every file in the open folder, so the toolbar button also does something with nothing
    /// selected. The sandbox's own folder goes to Downloads; the shared folder opens in Finder.
    private func saveSelectedOrFolder() async {
        switch drive.source {
        case .shared:
            drive.reveal(SandboxEntry(path: drive.path.joined(separator: "/"),
                                      name: drive.path.last ?? "share",
                                      isDirectory: true, isSymbolicLink: false, size: 0, modified: nil))
        case .home:
            for entry in drive.entries where !entry.isDirectory {
                _ = await drive.download(entry)
                if drive.error != nil { return }
            }
        }
    }
}

/// One row: a folder opens on a click, a file previews.
private struct FileRow: View {
    let entry: SandboxEntry
    @ObservedObject var drive: SandboxDrive
    let open: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: open) {
            HStack(spacing: 8) {
                Image(systemName: entry.symbol)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(entry.isDirectory ? Theme.accent : Color.secondary)
                    .frame(width: 16)
                Text(entry.name)
                    .font(.callout)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 8)
                Text(entry.isDirectory ? "—" : SandboxDrive.formatted(bytes: entry.size))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(width: 64, alignment: .trailing)
                if let modified = entry.modified {
                    Text(modified, format: .dateTime.year().month().day())
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                        .frame(width: 80, alignment: .trailing)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(hovering ? Color.primary.opacity(0.05) : Color.clear)
        .onHover { hovering = $0 }
        .help(entry.path)
        .contextMenu {
            Button(entry.isDirectory ? "Open" : "Preview", action: open)
            if !entry.isDirectory {
                Button("Save to Downloads…") {
                    Task { await drive.download(entry) }
                }
            }
            Button("Copy Path") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(drive.root + "/" + entry.path, forType: .string)
            }
            if drive.source == .shared {
                Button("Show in Finder") { drive.reveal(entry) }
            }
        }
    }
}

/// Shows a file from the sandbox: text inline, images as images, anything else through this Mac's
/// default app for that kind of file.
private struct FilePreviewSheet: View {
    @Environment(\.dismiss) private var dismiss
    let entry: SandboxEntry
    @ObservedObject var drive: SandboxDrive
    @State private var url: URL?
    @State private var text: String?
    @State private var image: NSImage?
    @State private var error: String?
    @State private var loading = true

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: entry.symbol).foregroundStyle(.secondary)
                Text(entry.name).font(.headline).lineLimit(1).truncationMode(.middle)
                Spacer()
                if drive.source == .home {
                    Button("Save to Downloads…") { Task { await drive.download(entry) } }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
                Button("Open") { openExternally() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                Button("Done") { dismiss() }
                    .buttonStyle(.borderedProminent)
                    .tint(Theme.accent)
                    .controlSize(.small)
            }
            .padding(12)
            Divider()
            Group {
                if loading {
                    ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
                } else if let error {
                    ContentUnavailableView {
                        Label("Can’t preview this file", systemImage: "doc.questionmark")
                    } description: {
                        Text(error)
                    }
                } else if let image {
                    ScrollView {
                        Image(nsImage: image)
                            .resizable()
                            .scaledToFit()
                            .padding(12)
                    }
                } else if let text {
                    ScrollView {
                        Text(text)
                            .font(.system(.callout, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(12)
                    }
                } else {
                    Text("No preview for this kind of file. Use Open.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .frame(minWidth: 520, minHeight: 340)
        }
        .task { await load() }
    }

    private func load() async {
        loading = true
        defer { loading = false }
        do {
            let file = try await drive.previewURL(for: entry)
            url = file
            let readable = Self.isText(entry.name)
            if readable {
                text = Self.readText(at: file)
            } else if let loaded = NSImage(contentsOf: file) {
                image = loaded
            }
        } catch let failure {
            error = SandboxDrive.message(failure)
        }
    }

    private func openExternally() {
        guard let url else { return }
        NSWorkspace.shared.open(url)
    }

    private static func isText(_ name: String) -> Bool {
        let known = ["py", "swift", "sh", "js", "ts", "json", "yaml", "yml", "toml", "md", "txt",
                     "csv", "log", "html", "css", "xml", "ini", "cfg", "conf", "sql", "rs", "go",
                     "c", "h", "cpp", "java", "rb", "pl", "env", "gitignore"]
        let suffix = (name as NSString).pathExtension.lowercased()
        if known.contains(suffix) { return true }
        guard let type = UTType(filenameExtension: suffix) else { return false }
        return type.conforms(to: .text) || type.conforms(to: .sourceCode)
    }

    private static func readText(at url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        let data = (try? handle.read(upToCount: SandboxDrive.previewTextBytes)) ?? Data()
        guard !data.isEmpty else { return "" }
        // Invalid UTF-8 means this is not really text: let Open handle it.
        guard let text = String(data: data, encoding: .utf8) else { return nil }
        return data.count >= SandboxDrive.previewTextBytes ? text + "\n… (first \(SandboxDrive.formatted(bytes: Int64(SandboxDrive.previewTextBytes))) shown)" : text
    }
}
