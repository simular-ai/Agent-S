enum GuestClipboard {
    static let supervisorPath = "/usr/local/lib/sai/supervise-clipboard"

    /// Keep the X11 agent in the desktop's login session, where spice-vdagentd can see it.
    /// A resumed desktop may already have an agent from the old autostart script.
    static let supervisor = #"""
    #!/bin/bash
    set -eu
    desktop=$1
    exec 9>"${XDG_RUNTIME_DIR:-/run/user/$UID}/agent-s-clipboard.lock"
    flock -n 9 || exit 0
    while kill -0 "$desktop" 2>/dev/null; do
      if ! pgrep -u "$UID" -x spice-vdagent >/dev/null; then
        spice-vdagent -x 9>&- || :
      fi
      sleep 2
    done
    """#

    static let startCommand = #"""
    if ! command -v spice-vdagent >/dev/null; then exit 0; fi
    autostart="$HOME/.config/openbox/autostart"
    entry='\#(supervisorPath) "$(/usr/bin/pgrep -u "$(/usr/bin/id -u)" -xo openbox)" >/dev/null 2>&1 &'
    mkdir -p "$(dirname "$autostart")" &&
      { grep -Fxq -- "$entry" "$autostart" 2>/dev/null || printf '\n%s\n' "$entry" >> "$autostart"; } || exit 1

    # Saved desktops do not run Openbox autostart again. Join the existing desktop session
    # before dropping privileges, so recovery preserves its apps and active windows.
    sudo -n /bin/bash -s <<'AGENT_S_CLIPBOARD'
    set -eu
    uid=$(id -u sai)
    desktop=
    for attempt in {1..5}; do
      desktop=$(/usr/bin/pgrep -u "$uid" -xo openbox) && break
      sleep 1
    done
    test -n "$desktop"
    session=$(loginctl show-seat seat0 -p ActiveSession --value)
    scope=$(loginctl show-session "$session" -p Scope --value)
    [[ $scope =~ ^session-[[:alnum:]]+\.scope$ ]]
    cgroup="/user.slice/user-$uid.slice/$scope"
    grep -Fxq "0::$cgroup" "/proc/$desktop/cgroup"
    printf '%s\n' "$$" > "/sys/fs/cgroup$cgroup/cgroup.procs"
    cd /home/sai
    exec /usr/bin/setpriv --reuid=sai --regid=sai --init-groups /usr/bin/env \
      HOME=/home/sai DISPLAY=:0 XAUTHORITY=/home/sai/.Xauthority \
      /usr/bin/setsid -f "\#(supervisorPath)" "$desktop" </dev/null >/dev/null 2>&1
    AGENT_S_CLIPBOARD
    """#
}
