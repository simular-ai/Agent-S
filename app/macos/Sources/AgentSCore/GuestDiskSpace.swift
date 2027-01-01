import Foundation

/// Keeping the sandbox's disk from filling up.
///
/// The guest has one fixed-size disk, and agents leave clones, dependency installs, build output
/// and package caches behind in every task. When it fills, every harness fails at its next write
/// (`ENOSPC`), including a turn that asks the agent to clean up. So the app frees space itself:
///
/// - a daily timer in the guest runs `free-space routine`;
/// - before every turn the app runs `free-space ensure`, which does nothing while there is room
///   and otherwise frees space in stages, each removing more recent leftovers than the last.
///
/// Only things that can be rebuilt are removed: temporary files, package manager caches, and
/// dependency or build folders in `~/work` projects nobody has changed for a while. Project
/// sources are never deleted; when cleanup is not enough the app names the largest projects.
public enum GuestDiskSpace {
    public static let scriptPath = "/usr/local/lib/sai/free-space"
    static let serviceName = "agent-s-free-space"

    /// Free space below which a turn may fail partway (a dependency install, a clone).
    public static let lowRootMiB = 3072
    public static let lowTmpMiB = 128
    /// Below these, a turn would fail at its first write, so it is not started.
    public static let criticalRootMiB = 512
    public static let criticalTmpMiB = 16

    /// Bounded: removing large dependency trees takes a while, and the turn waits for it.
    public static let ensureTimeoutSeconds = 90

    /// Run on the host before a turn, over SSH. Prints the report `Report.parse` reads.
    public static var ensureCommand: String {
        "sudo -n /usr/bin/timeout --kill-after=5s \(ensureTimeoutSeconds)s \(scriptPath) ensure \(lowRootMiB) \(lowTmpMiB)"
    }

    /// The guest script. Runs as root; the agent's files belong to `sai`.
    static let script = #"""
#!/bin/bash
# Frees disk space in the Agent S sandbox. Removes only what can be rebuilt: temporary files,
# package manager caches, and dependency or build folders in ~/work projects that have not
# changed for a while. Project sources are never removed.
#   free-space routine                    daily upkeep (run by agent-s-free-space.timer)
#   free-space ensure <root MiB> <tmp MiB> before a turn: free more, in stages, until / and /tmp
#                                         have that much room; then report what is left
set -u
user_home=/home/\#(GuestSetup.user)
work=$user_home/work

exec 9>/run/agent-s-free-space.lock
flock -w 60 9 || exit 0

avail_mib() { df -Pm "$1" 2>/dev/null | awk 'NR == 2 { print $4 }'; }

# True when nothing under $1 changed in the last $2 minutes. Dependency trees and git objects
# are skipped: installs and fetches touch them without anyone working on the project. With
# "files", folder times are ignored too: creating node_modules touches its project folder.
idle() {
  local only=()
  [ "${3:-}" = files ] && only=(! -type d)
  [ -z "$(find "$1" -xdev \( -name node_modules -o -name .git \) -prune -o \
          "${only[@]}" -newermt "$2 minutes ago" -print -quit 2>/dev/null)" ]
}

# Top-level entries of /tmp and /var/tmp nothing has touched for $1 minutes.
clear_tmp() {
  local dir entry
  for dir in /tmp /var/tmp; do
    for entry in "$dir"/* "$dir"/.[!.]*; do
      [ -e "$entry" ] || continue
      case "${entry##*/}" in
        .X*|.ICE-unix|.font-unix|systemd-private-*|tmux-*|ssh-*) continue ;;
      esac
      idle "$entry" "$1" && rm -rf --one-file-system -- "$entry"
    done
  done
}

# Dependency and build folders in ~/work projects with no changes for $1 minutes.
clear_dependencies() {
  local project
  [ -d "$work" ] || return 0
  for project in "$work"/* "$work"/.[!.]*; do
    [ -d "$project" ] && [ ! -L "$project" ] || continue
    [ "${project##*/}" = agent-s-attachments ] && continue
    idle "$project" "$1" files || continue
    find "$project" -xdev -mindepth 1 -type d \( \
         -name node_modules -o -name .next -o -name .turbo -o -name .parcel-cache \
         -o -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \
         -o \( \( -name .venv -o -name venv \) -execdir test -f {}/pyvenv.cfg \; \) \
         -o \( -name target -execdir test -f Cargo.toml \; \) \
         -o \( -name .build -execdir test -f Package.swift \; \) \
         -o -name .gradle \
         \) -prune -exec rm -rf --one-file-system -- {} + 2>/dev/null
  done
}

clear_caches() {
  local home
  for home in "$user_home" /root; do
    rm -rf --one-file-system -- \
      "$home/.npm/_cacache" "$home/.cache/pip" "$home/.cache/uv" "$home/.cache/yarn" \
      "$home/.cache/pnpm" "$home/.local/share/pnpm/store" "$home/.cache/go-build" \
      "$home/.cargo/registry/cache" "$home/.nuget/packages" "$home/.local/share/NuGet" \
      "$home/.gradle/caches" "$home/.m2/repository" 2>/dev/null
  done
}

stage() {
  case "$1" in
    1) clear_tmp $((2 * 24 * 60))
       apt-get clean >/dev/null 2>&1
       journalctl --vacuum-size=200M >/dev/null 2>&1
       clear_dependencies $((7 * 24 * 60)) ;;
    2) clear_caches
       clear_tmp $((6 * 60))
       clear_dependencies $((2 * 24 * 60)) ;;
    3) clear_tmp 30
       clear_dependencies $((6 * 60)) ;;
  esac
}

roomy() { [ "$(avail_mib /)" -ge "$1" ] && [ "$(avail_mib /tmp)" -ge "$2" ]; }

case "${1:-}" in
  routine)
    stage 1
    roomy $((8 * 1024)) 256 || stage 2
    ;;
  ensure)
    want_root=${2:?}; want_tmp=${3:?}
    for n in 1 2 3; do
      roomy "$want_root" "$want_tmp" && break
      stage "$n"
    done
    echo "AGENT_S_DISK root=$(avail_mib /) tmp=$(avail_mib /tmp)"
    if ! roomy "$want_root" "$want_tmp"; then
      du -xsm "$work"/* "$work"/.[!.]* 2>/dev/null | sort -rn | head -5 |
        while read -r mib path; do echo "AGENT_S_DISK_LARGE $mib ${path#"$user_home"/}"; done
    fi
    ;;
  *)
    echo "usage: free-space routine | free-space ensure <root MiB> <tmp MiB>" >&2
    exit 2
    ;;
esac
"""#

    static let service = """
        [Unit]
        Description=Agent S: free disk space
        [Service]
        Type=oneshot
        Nice=10
        IOSchedulingClass=idle
        ExecStart=\(scriptPath) routine
        """

    static let timer = """
        [Unit]
        Description=Agent S: free disk space daily
        [Timer]
        OnBootSec=10min
        OnUnitActiveSec=1d
        Persistent=true
        [Install]
        WantedBy=timers.target
        """

    /// Installs the script and its daily timer; part of `GuestTools.installScriptsCommand`.
    static var installCommand: String {
        func put(_ content: String, _ path: String, _ mode: String) -> String {
            let data = Data(content.utf8).base64EncodedString()
            return "echo \(data) | base64 -d | sudo tee \(path) >/dev/null && sudo chmod \(mode) \(path)"
        }
        return [
            "sudo mkdir -p \((scriptPath as NSString).deletingLastPathComponent)",
            put(script, scriptPath, "755"),
            put(service, "/etc/systemd/system/\(serviceName).service", "644"),
            put(timer, "/etc/systemd/system/\(serviceName).timer", "644"),
            "sudo systemctl daemon-reload",
            "sudo systemctl enable --now \(serviceName).timer >/dev/null 2>&1",
        ].joined(separator: " && ")
    }

    /// What `free-space ensure` found after any cleanup.
    public struct Report: Equatable, Sendable {
        public struct Folder: Equatable, Sendable {
            /// Relative to the home folder.
            public var path: String
            public var mib: Int
        }

        public var rootMiB: Int
        public var tmpMiB: Int
        /// The largest `~/work` entries, biggest first; listed only when space stayed low.
        public var largest: [Folder] = []

        public static func parse(_ output: String) -> Report? {
            var report: Report?
            var largest: [Folder] = []
            for line in output.split(whereSeparator: \.isNewline) {
                let fields = line.split(separator: " ", maxSplits: 2).map(String.init)
                switch fields.first {
                case "AGENT_S_DISK":
                    let values = Dictionary(fields.dropFirst().flatMap { $0.split(separator: " ") }.compactMap { field in
                        let pair = field.split(separator: "=", maxSplits: 1)
                        return pair.count == 2 ? Int(pair[1]).map { (String(pair[0]), $0) } : nil
                    }, uniquingKeysWith: { $1 })
                    if let root = values["root"], let tmp = values["tmp"] { report = Report(rootMiB: root, tmpMiB: tmp) }
                case "AGENT_S_DISK_LARGE" where fields.count == 3:
                    if let mib = Int(fields[1]) { largest.append(Folder(path: fields[2], mib: mib)) }
                default:
                    continue
                }
            }
            report?.largest = largest
            return report
        }

        /// A turn would fail at its first write.
        public var isCritical: Bool { rootMiB < criticalRootMiB || tmpMiB < criticalTmpMiB }
        public var isLow: Bool { rootMiB < lowRootMiB || tmpMiB < lowTmpMiB }

        /// Shown in the chat when cleanup left too little room; nil when there is enough.
        public var message: String? {
            guard isLow else { return nil }
            let diskLow = rootMiB < lowRootMiB
            var text: String
            switch (diskLow, isCritical) {
            case (true, true): text = "The sandbox is out of disk space (\(GuestDiskSpace.size(rootMiB)) free), so this turn wasn’t started."
            case (true, false): text = "The sandbox is low on disk space (\(GuestDiskSpace.size(rootMiB)) free)."
            case (false, true): text = "The sandbox’s temporary folder is full, so this turn wasn’t started."
            case (false, false): text = "The sandbox’s temporary folder is nearly full."
            }
            text += " Agent S already cleared caches, temporary files and the dependencies of idle projects."
            if !largest.isEmpty {
                let list = largest.map { "~/\($0.path) (\(GuestDiskSpace.size($0.mib)))" }.joined(separator: ", ")
                text += " The largest folders are \(list)."
            }
            if !diskLow {
                text += isCritical ? " Turn the sandbox off and back on to clear it, then send again." : ""
            } else if isCritical {
                text += " Delete what you no longer need from the sandbox’s terminal, then send again."
            } else {
                text += " Delete what you no longer need, or ask the agent to."
            }
            return text
        }
    }

    static func size(_ mib: Int) -> String {
        mib >= 1024 ? String(format: "%.1f GB", Double(mib) / 1024) : "\(mib) MB"
    }
}
