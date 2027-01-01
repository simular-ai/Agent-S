import Foundation

/// The guest's screen tools, installed by the app on every start (so existing computers get
/// updates too): `web` for websites, and `ui` to launch apps, inspect the focused window's
/// accessibility tree with refs (through simulang), click and type by ref, press keys and take
/// screenshots. Clicking a named element is far easier for a small local model than guessing
/// pixel positions from a screenshot.
public enum GuestTools {
    public static let uiPath = "/usr/local/bin/ui"
    public static let uiScriptPath = "/usr/local/lib/sai/ui.ts"
    static let desktopLeasePath = "/usr/local/lib/sai/desktop-lease"
    static let desktopLauncherPath = "/usr/local/lib/sai/launch-desktop-app"
    public static let desktopTakeoverCommand = "\(desktopLeasePath) --takeover"
    public static let desktopTakeoverReady = "AGENT_S_DESKTOP_TAKEOVER_READY"

    /// `/usr/local/bin/ui`: sets up the display and accessibility bus, then runs a verb.
    public static let ui = #"""
#!/bin/bash
# The agent's way to use the screen: open a site, read the focused window as an accessibility
# tree with refs, click and type by ref, press keys, or take a screenshot.
#   ui open <url>                  open Chromium (with its accessibility tree switched on)
#   ui launch <app> [args...]      launch an installed desktop app on the computer
#   ui tree [--all]                list the focused window's elements, each with [ref=N]
#   ui click <ref>                 click an element
#   ui type <ref> <text> [--enter] type into a text field (replacing its text)
#   ui plan '<json>'               run 1-8 click or fill steps in one call, checking each result
#   ui key <keys...>               press keys, e.g. ui key ctrl+l   ui key Return
#   ui screenshot                  save a half-size screenshot and print its path
#   ui release                     let another turn use the desktop
export DISPLAY="${DISPLAY:-:0}"
exec \#(desktopLeasePath) "$@"
"""#

    static let uiActionPath = "/usr/local/lib/sai/ui-action"

    static let uiAction = #"""
#!/bin/bash
if [ "${1:-}" = launch ]; then
  shift
  exec \#(desktopLauncherPath) "$@"
fi
export DISPLAY="${DISPLAY:-:0}"

# Commands come in over SSH, outside the desktop session: borrow its D-Bus, where the
# accessibility bus lives.
if [ -z "$DBUS_SESSION_BUS_ADDRESS" ]; then
  pid=$(pgrep -x openbox | head -1)
  if [ -n "$pid" ]; then
    export "$(tr '\0' '\n' < "/proc/$pid/environ" | grep '^DBUS_SESSION_BUS_ADDRESS=')"
  fi
fi
# Apps only publish their accessibility trees while this is on.
dbus-send --session --dest=org.a11y.Bus /org/a11y/bus org.freedesktop.DBus.Properties.Set \
  string:org.a11y.Status string:IsEnabled variant:boolean:true >/dev/null 2>&1

case "$1" in
  open)
    shift
    AGENT_S_BROWSER_AGENT= AGENT_S_BROWSER_FOREGROUND=1 exec web open "$@"
    ;;
  browser)
    shift
    AGENT_S_BROWSER_AGENT= AGENT_S_BROWSER_VISIBLE=1 exec web "$@"
    ;;
  key)
    shift
    xdotool key "$@" && echo "Pressed $*."
    ;;
  screenshot)
    capture="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/agent-s-desktop/${AGENT_S_DESKTOP_TURN:-manual}"
    mkdir -p "$capture" || exit 1
    scrot -o -t 50 "$capture/screen.png" && echo "$capture/screen-thumb.png"
    ;;
  *)
    # `simulang run` would take --flags as its own; hand them to the script as plain words.
    args=()
    for a in "$@"; do case "$a" in --enter) args+=(+enter) ;; --all) args+=(+all) ;; *) args+=("$a") ;; esac; done
    simulang run /usr/local/lib/sai/ui.ts "${args[@]}" 2> >(grep -v -e OPENROUTER -e '^\[info\]' >&2)
    ;;
esac
"""#

    /// Serialize desktop commands and reserve focus briefly across inspection and input calls.
    static let desktopLease = #"""
#!/bin/bash
umask 077
state="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/agent-s-desktop"
mkdir -p "$state" || exit 1
turn="${AGENT_S_DESKTOP_TURN:-}"
if [[ ${1:-} == --takeover ]]; then
  exec flock --close -w 1 "$state/takeover" "$0" --wait-for-desktop
fi
if [[ ${1:-} == --wait-for-desktop ]]; then
  # Reserve the next handoff and let any command already on the desktop finish.
  deadline=$((SECONDS + 50))
  while (( SECONDS < deadline )); do
    # Readability here means the host released or disconnected before we got the screen.
    if read -r -t 0; then exit 0; fi
    flock --close -w 0.1 -E 75 "$state/lock" "$0" --locked takeover-ready
    result=$?
    if (( result == 0 )); then
      printf '%s\n' '\#(desktopTakeoverReady)'
      # The SSH connection owns the takeover. Closing stdin releases it without a cleanup file.
      read -r _ || :
      exit 0
    fi
    if (( result != 75 )); then exit "$result"; fi
  done
  exit 1
fi

check_takeover() {
  if ! flock -s -n "$state/takeover" true; then
    echo 'The user is taking over the sandbox desktop. Wait for them to release control, then inspect it again.' >&2
    exit 1
  fi
}

if [[ ${1:-} == release ]]; then
  exec flock --close -w 2 "$state/lock" "$0" --locked release
fi
if [[ ${1:-} != --locked ]]; then
  deadline=$((SECONDS + 45))
  while (( SECONDS < deadline )); do
    check_takeover
    flock --close -w 5 -E 75 "$state/lock" "$0" --locked "$@"
    result=$?
    if (( result != 75 )); then exit "$result"; fi
    sleep 0.2
  done
  echo "The shared desktop is busy. Try again." >&2
  exit 1
fi
shift
verb="${1:-tree}"

if [[ $verb == takeover-ready ]]; then
  # Refs and focus captured before user input can't authorize a later command.
  : > "$state/lease"
  exit $?
fi
read -r owner expires window 2>/dev/null < "$state/lease" || :
if [[ $verb == release ]]; then
  if [[ -n $turn && $turn == "$owner" ]]; then : > "$state/lease"; fi
  exit 0
fi
check_takeover

# Use monotonic time so a clock change cannot extend a desktop reservation.
read -r now _ < /proc/uptime
now=${now%%.*}
if [[ -n $owner ]] && (( now < expires )); then
  [[ $turn == "$owner" ]] || exit 75
else
  owner=
  window=
fi

case "$verb" in
  click|type|key)
    if [[ -n $turn ]]; then
      focused=$(xdotool getactivewindow 2>/dev/null) || focused=
      if [[ -z $window || $window != "$focused" ]]; then
        echo "Desktop focus is no longer reserved for this view. Run ui tree or ui screenshot again." >&2
        exit 1
      fi
    fi
    ;;
esac

/usr/bin/timeout --kill-after=2s 45s \#(uiActionPath) "$@"
result=$?
if [[ -n $turn && $result == 0 ]]; then
  case "$verb" in
    tree|screenshot) window=$(xdotool getactivewindow 2>/dev/null) || window= ;;
    *) window= ;;
  esac
  read -r now _ < /proc/uptime
  printf '%s %s %s\n' "$turn" "$((${now%%.*} + 20))" "$window" > "$state/lease"
else
  : > "$state/lease"
fi
exit "$result"
"""#

    /// The simulang script behind `ui tree`, `ui click` and `ui type`.
    public static let uiScript = #"""
// The agent's screen verbs that need the accessibility tree, run by /usr/local/bin/ui.
//   ui tree [--all]                 the focused window, one element per line with [ref=N]
//   ui click <ref>                  press/select/toggle the element (pointer click as fallback)
//   ui type <ref> <text> [--enter]  focus a text field, replace its text, optionally press Enter
//   ui plan '<json>'                run 1-8 click/fill steps in one call, checking each result
// Refs number the elements in tree order, so they stay valid until the window changes:
// take a fresh `ui tree` after anything that changes the page.
import { Machine, AccessibilitySnapshot, AccessibilityTree, AriaRole, TraversalOrder, ariaRoleToString } from '@simular-ai/simulang-js'
import type { AccessibilityNodeJs } from '@simular-ai/simulang-js'
import { execFileSync } from 'node:child_process'

const [command = 'tree', ...args] = process.argv.slice(2)
const machine = Machine.local()

function snapshot(): AccessibilitySnapshot {
  const window = machine.focusedWindow()
  if (!window) {
    console.error('Nothing is open on the screen yet. Start an app with ui launch <app> or open a website with ui open <url>, then run ui tree.')
    process.exit(1)
  }
  return AccessibilitySnapshot.fromWindow(window)
}

// Lines a person would never act on: unnamed wrappers and Chromium's empty alert/badge nodes.
const noise = /^\s*- (alert|group|toolbar|section|generic|text|button|image|img|separator)( \[disabled\])? \[ref=\d+\]$/

function tree(all: boolean): string {
  const text = snapshot().print({ maxChars: 100 })
  return all ? text : text.split('\n').filter((line) => !noise.test(line)).join('\n')
}

function pointerClick(source: AccessibilitySnapshot | AccessibilityTree, ref: number) {
  const [x, y] = source.clickablePoint(ref, true)
  execFileSync('xdotool', ['mousemove', String(Math.round(x)), String(Math.round(y)), 'click', '1'])
}

function ref(value: string | undefined): number {
  const n = Number(value)
  if (!Number.isInteger(n) || n < 0) {
    console.error(`Expected a ref number from ui tree, got "${value ?? ''}"`)
    process.exit(2)
  }
  return n
}

// --- Checked plans -------------------------------------------------------------------------
// One call runs up to eight clicks or text fills in the same window, checking the expected
// result after each one and stopping before the next action when a check fails. The window is
// first matched by title (and PID when given), then pinned by its X11 window ID for the plan.

type Selector = { role: string; name: string; value?: string }
type Step = { action: 'click'; target: Selector; expect: Selector }
  | { action: 'fill'; target: Selector; text: string }
type Plan = { window: string; pid?: number; steps: Step[] }

const actionable = new Set(['button', 'link', 'textbox', 'searchbox', 'combobox', 'checkbox', 'radio',
  'switch', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option', 'slider', 'spinbutton'])

function fields(value: unknown, required: string[], optional: string[] = []): value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const keys = Object.keys(value)
  return required.every((key) => keys.includes(key)) && keys.every((key) => required.includes(key) || optional.includes(key))
}

function selector(value: unknown, allowsValue = false): value is Selector {
  return fields(value, ['role', 'name'], allowsValue ? ['value'] : [])
    && typeof value.role === 'string' && /^[a-z][a-z0-9]*$/.test(value.role)
    && typeof value.name === 'string' && value.name.trim().length > 0
    && (value.value === undefined || typeof value.value === 'string')
}

function parsePlan(): Plan {
  const usage = 'Expected one JSON plan with a window title, and 1-8 click or fill steps. Read the title from the first line of ui tree.'
  if (args.length !== 1 || args[0].length > 16_384) throw new Error(usage)
  let plan: unknown
  try { plan = JSON.parse(args[0]) } catch { throw new Error(usage) }
  if (!fields(plan, ['window', 'steps'], ['pid']) || typeof plan.window !== 'string' || !plan.window.trim()
    || (plan.pid !== undefined && (typeof plan.pid !== 'number' || !Number.isSafeInteger(plan.pid) || plan.pid <= 0))
    || !Array.isArray(plan.steps) || plan.steps.length < 1 || plan.steps.length > 8) throw new Error(usage)
  for (const [index, step] of plan.steps.entries()) {
    if (fields(step, ['action', 'target', 'expect']) && step.action === 'click'
      && selector(step.target) && selector(step.expect, true) && actionable.has(step.target.role)) continue
    if (fields(step, ['action', 'target', 'text']) && step.action === 'fill'
      && selector(step.target) && ['textbox', 'searchbox', 'combobox'].includes(step.target.role)
      && typeof step.text === 'string') continue
    throw new Error(`Invalid action, target, or expectation in step ${index + 1}.`)
  }
  return plan as Plan
}

const clean = (text: string) => String(text || '').replace(/\s+/g, ' ').trim()

const roles = new Map<string, AriaRole>()
for (const value of Object.values(AriaRole)) {
  if (typeof value === 'number') roles.set(ariaRoleToString(value), value)
}

function checkPlanWindow(plan: Plan, windowId?: number) {
  const front = machine.focusedWindow()
  const id = front?.id
  if (!front || id == null) throw new Error('No identifiable window is focused.')
  if (windowId !== undefined && id !== windowId) {
    throw new Error('The focused window changed during the plan.')
  }
  if (clean(front.title) !== clean(plan.window)) {
    throw new Error(`The focused window is "${clean(front.title)}", not "${clean(plan.window)}".`)
  }
  if (plan.pid !== undefined && front.pid !== plan.pid) {
    throw new Error(`The focused window belongs to PID ${front.pid}, not ${plan.pid}.`)
  }
  return { front, id }
}

function findExact(plan: Plan, windowId: number, expected: Selector) {
  const { front } = checkPlanWindow(plan, windowId)
  const tree = AccessibilityTree.fromWindow(front)
  if (tree.find(TraversalOrder.DepthFirst, null, null, false, 1).length === 0) {
    throw new Error('The accessibility tree is not available for this window.')
  }
  const role = roles.get(expected.role)
  let nodes: AccessibilityNodeJs[] = []
  if (role !== undefined) {
    const name = clean(expected.name)
    // Every normalized exact match contains this word before normalization as well.
    // Filtering on the entire name could hide matches with different whitespace.
    const word = name.split(' ').reduce((longest, part) => part.length > longest.length ? part : longest)
    const matchesName = (node: AccessibilityNodeJs) => clean(node.name || node.description || '') === name
    const first = tree.find(TraversalOrder.DepthFirst, role, word, false, 2)
    nodes = first.filter(matchesName)
    if (first.length === 2 && nodes.length < 2) {
      nodes = tree.find(TraversalOrder.DepthFirst, role, word).filter(matchesName)
    }
  }
  checkPlanWindow(plan, windowId)
  return { tree, nodes }
}

function observed(plan: Plan, windowId: number, expected: Selector): boolean {
  const { nodes } = findExact(plan, windowId, expected)
  if (nodes.length > 1) throw new Error('The expected control matches more than one element.')
  return nodes.length === 1 && (expected.value === undefined || nodes[0].value === expected.value)
}

function click(tree: AccessibilityTree, id: number, role: string) {
  try {
    switch (role) {
      case 'tab':
      case 'radio':
      case 'option': tree.select(id); break
      case 'combobox': tree.expandCollapse(id); break
      case 'checkbox':
      case 'switch': tree.toggle(id); break
      default: tree.activate(id)
    }
  } catch {
    pointerClick(tree, id)
  }
}

function fill(tree: AccessibilityTree, id: number, text: string) {
  try {
    tree.setValue(id, text)
  } catch {
    pointerClick(tree, id)
    execFileSync('xdotool', ['key', 'ctrl+a'])
    if (text === '') execFileSync('xdotool', ['key', 'BackSpace'])
    else execFileSync('xdotool', ['type', '--delay', '20', '--', text])
  }
}

async function runPlan(plan: Plan) {
  let verified = 0
  let windowId: number | undefined
  for (const [index, step] of plan.steps.entries()) {
    let attempted = false
    try {
      windowId ??= checkPlanWindow(plan).id
      const { tree, nodes } = findExact(plan, windowId, step.target)
      const target = nodes[0]
      const id = target?.refId
      if (nodes.length !== 1 || id == null || target.isEnabled !== true) {
        throw new Error('The target must identify one enabled accessibility control.')
      }
      const expected = step.action === 'fill' ? { ...step.target, value: step.text } : step.expect
      const already = step.action === 'fill'
        ? target.value === step.text
        : observed(plan, windowId, expected)
      if (step.action === 'click' && already) {
        throw new Error('The expected result is already present before the click.')
      }
      checkPlanWindow(plan, windowId)
      if (!already) {
        attempted = true
        if (step.action === 'click') {
          click(tree, id, step.target.role)
        } else {
          fill(tree, id, step.text)
        }
        const deadline = performance.now() + 1500
        while (true) {
          if (observed(plan, windowId, expected)) break
          if (performance.now() >= deadline) throw new Error('The expected result did not appear.')
          await new Promise((resolve) => setTimeout(resolve, 100))
        }
      }
      verified++
      console.log(`Step ${index + 1} verified.`)
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Accessibility operation failed.'
      const state = attempted ? 'This action may have taken effect.' : 'This action was not run.'
      console.error(`Stopped at step ${index + 1}: ${detail} ${state} ${verified} of ${plan.steps.length} steps verified. Inspect the current UI before continuing.`)
      process.exitCode = 1
      return
    }
  }
  console.log(`Verified all ${verified} plan steps.`)
}

switch (command) {
  case 'plan': {
    let plan: Plan
    try { plan = parsePlan() } catch (error) {
      console.error(error instanceof Error ? error.message : 'Invalid GUI plan.')
      process.exit(2)
    }
    await runPlan(plan)
    break
  }
  case 'tree':
    console.log(tree(args.includes('+all')))
    break
  case 'click': {
    const s = snapshot()
    const n = ref(args[0])
    try {
      s.click(n)
    } catch {
      pointerClick(s, n)
    }
    console.log(`Clicked ref ${n}. Run ui tree to see the result.`)
    break
  }
  case 'type': {
    const s = snapshot()
    const n = ref(args[0])
    const enter = args.includes('+enter')
    const text = args.slice(1).filter((a) => a !== '+enter').join(' ')
    pointerClick(s, n)
    execFileSync('xdotool', ['key', 'ctrl+a'])
    execFileSync('xdotool', ['type', '--delay', '20', text])
    if (enter) execFileSync('xdotool', ['key', 'Return'])
    console.log(`Typed into ref ${n}${enter ? ' and pressed Enter' : ''}. Run ui tree to see the result.`)
    break
  }
  default:
    console.error(`Unknown command "${command}". Use: ui open <url> | ui launch <app> [args...] | ui tree | ui click <ref> | ui type <ref> <text> [--enter] | ui key <keys> | ui screenshot | ui plan '<json>'`)
    process.exit(2)
}
"""#

    /// Ask the desktop's user manager to start an app independently of the shell tool.
    static let desktopLauncher = #"""
#!/bin/bash
if [ "$#" -eq 0 ] || [ -z "$1" ]; then
  echo "Use: ui launch <desktop-id, executable, or absolute .desktop file> [args...]" >&2
  exit 2
fi
app=$1
shift

find_desktop_file() {
  local name="${1%.desktop}.desktop" root directory file relative
  local -a data_dirs
  IFS=: read -r -a data_dirs <<< "${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
  for root in "${XDG_DATA_HOME:-$HOME/.local/share}" "${data_dirs[@]}" \
      "$HOME/.local/share/flatpak/exports/share" /var/lib/flatpak/exports/share; do
    [[ $root == /* ]] || continue
    directory="$root/applications"
    file="$directory/$name"
    if [[ -f $file && -r $file ]]; then
      printf '%s\n' "$file"
      return 0
    fi
    # Desktop IDs turn slashes in paths below applications/ into dashes.
    [[ $name == *-* && -d $directory ]] || continue
    while IFS= read -r -d '' file; do
      relative=${file#"$directory/"}
      if [[ ${relative//\//-} == "$name" && -f $file && -r $file ]]; then
        printf '%s\n' "$file"
        return 0
      fi
    done < <(find "$directory" -mindepth 2 -name '*.desktop' -print0 2>/dev/null)
  done
  return 1
}

desktop_file=
case "$app" in
  /*.desktop)
    if [[ ! -f $app || ! -r $app ]]; then
      printf 'Desktop file is unavailable: %s\n' "$app" >&2
      exit 1
    fi
    desktop_file=$app
    ;;
  */*) ;;
  *) desktop_file=$(find_desktop_file "$app") ;;
esac

if [[ -n $desktop_file ]]; then
  if ! gio=$(type -P -- gio); then
    echo "Desktop launching needs gio. Start the computer with the current Agent S build to install it." >&2
    exit 1
  fi
  command=("$gio" launch -- "$desktop_file" "$@")
else
  executable=$app
  if [[ $app != */* ]]; then
    executable=$(type -P -- "$app")
  fi
  if [[ ! -f $executable || ! -x $executable ]]; then
    printf 'No installed desktop entry or executable found for %s.\n' "$app" >&2
    exit 1
  fi
  command=("$executable" "$@")
fi
if [[ ${command[0]} != /* ]]; then command[0]="$PWD/${command[0]}"; fi

uid=$(id -u)
runtime="${XDG_RUNTIME_DIR:-/run/user/$uid}"
display=:0
authority="$HOME/.Xauthority"
desktop_bus=
desktop=$(pgrep -u "$uid" -xo openbox)
if [[ -n $desktop && -r /proc/$desktop/environ ]]; then
  while IFS= read -r -d '' setting; do
    case "$setting" in
      DISPLAY=*) display=${setting#*=} ;;
      XAUTHORITY=*) authority=${setting#*=} ;;
      DBUS_SESSION_BUS_ADDRESS=*) desktop_bus=${setting#*=} ;;
    esac
  done < "/proc/$desktop/environ"
fi

# The user manager must use its own bus. The desktop bus is for the app only.
# A service (rather than a scope) starts outside the harness's cgroup.
# Gio and other launchers can exit while their child keeps displaying the app.
options=(--user --quiet --collect --service-type=exec --expand-environment=no
  --property=ExitType=cgroup --property=StandardInput=null
  --description="Agent S desktop app" --working-directory="$PWD"
  --setenv="XDG_RUNTIME_DIR=$runtime" --setenv="DISPLAY=$display" --setenv="XAUTHORITY=$authority")
if [[ -n $desktop_bus ]]; then options+=(--setenv="DBUS_SESSION_BUS_ADDRESS=$desktop_bus"); fi
env -u DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR="$runtime" systemd-run "${options[@]}" -- "${command[@]}" || exit $?
printf 'Requested launch of %s. Use ui tree or ui screenshot to check the desktop.\n' "$app"
"""#

    public static let webPath = "/usr/local/bin/web"
    public static let webScriptPath = "/usr/local/lib/sai/web.mjs"
    private static let browserServiceName = "agent-s-browser.service"
    private static let backgroundBrowserServiceName = "agent-s-browser@"
    private static let backgroundBrowserLauncherPath = "/usr/local/lib/sai/start-background-browser"
    private static let browserLauncherPath = "/usr/local/lib/sai/start-browser"
    /// Pinned so every computer runs the same browser driver.
    public static let playwrightVersion = "1.65.1"

    /// The user manager starts Chromium outside the harness's per-turn process scope.
    static let browserService = """
        [Unit]
        Description=Agent S Chromium
        [Service]
        Type=exec
        ExecStart=\(browserLauncherPath)
        """

    static let browserLauncher = #"""
#!/bin/bash
# Use the existing guest desktop bus and X display so Chromium is visible and accessible.
desktop=$(pgrep -u "$(id -u)" -xo openbox)
if [ -n "$desktop" ]; then
  while IFS= read -r -d '' setting; do
    case "$setting" in DISPLAY=*|XAUTHORITY=*|DBUS_SESSION_BUS_ADDRESS=*) export "$setting" ;; esac
  done < "/proc/$desktop/environ"
fi
export DISPLAY="${DISPLAY:-:0}" XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}" ACCESSIBILITY_ENABLED=1

# Chromium runs as the same guest user and continues using its existing profile.
exec /usr/bin/chromium --no-first-run --start-maximized \
  --force-renderer-accessibility --remote-debugging-port=9222 --remote-debugging-address=127.0.0.1 \
  about:blank
"""#

    static let backgroundBrowserService = """
        [Unit]
        Description=Agent S background Chromium (%i)
        [Service]
        Type=exec
        ExecStart=\(backgroundBrowserLauncherPath) %i
        """

    static let backgroundBrowserLauncher = #"""
#!/bin/bash
umask 077
profile="$HOME/.agent-s/browsers/$1"
mkdir -p "$profile" || exit 1
# Chromium writes the chosen loopback port to DevToolsActivePort.
exec /usr/bin/chromium --headless --no-first-run --user-data-dir="$profile" \
  --remote-debugging-port=0 --remote-debugging-address=127.0.0.1 about:blank
"""#

    /// `/usr/local/bin/web`: the agent's browser, like box's browser tools. Drives the computer's
    /// Chromium through its debugging port (on the computer's loopback only) with Playwright.
    public static let web = #"""
#!/bin/bash
# The agent's browser: drives the computer's Chromium through its debugging port.
#   web open <url>                   go to a page (opens Chromium if needed)
#   web snapshot                     the page with [ref=eN] for every element you can use
#   web click <ref>                  click an element
#   web type <ref> <text> [--enter]  fill a text field, optionally press Enter
#   web read                         the page's visible text
#   web key <key> | web back | web scroll [down|up] | web tabs
#   web --visible tabs [url]           list tabs in the shared browser, optionally by origin
#   web --visible open <url>           open a new tab in the shared browser
#   web --visible --tab <id> snapshot  use a specific shared tab (also read, click, type, etc.)
if [[ ${1:-} == --visible && ${AGENT_S_BROWSER_VISIBLE:-} != 1 ]]; then
  shift
  exec \#(desktopLeasePath) browser "$@"
fi
service='\#(browserServiceName)'
port_file=
temporary_profile=
if [[ ${AGENT_S_BROWSER_VISIBLE:-} != 1 && ${AGENT_S_BROWSER_FOREGROUND:-} != 1 &&
      -n ${AGENT_S_DESKTOP_TURN:-} &&
      ${RUNTIME_DIRECTORY:-} == "/run/agent-s-browser-$AGENT_S_DESKTOP_TURN" ]]; then
  temporary_profile="$RUNTIME_DIRECTORY/profile"
  port_file="$temporary_profile/DevToolsActivePort"
elif [[ -n ${AGENT_S_BROWSER_AGENT:-} ]]; then
  if [[ ! $AGENT_S_BROWSER_AGENT =~ ^[a-f0-9-]{36}$ ]]; then
    echo "Invalid sandbox browser agent." >&2
    exit 1
  fi
  service="\#(backgroundBrowserServiceName)${AGENT_S_BROWSER_AGENT}.service"
  port_file="$HOME/.agent-s/browsers/$AGENT_S_BROWSER_AGENT/DevToolsActivePort"
fi

browser_ready() {
  local port=9222 endpoint=
  if [[ -n $port_file ]]; then
    local -a debugger
    mapfile -t debugger 2>/dev/null < "$port_file" || return 1
    port=${debugger[0]}
    endpoint=${debugger[1]}
    [[ $port =~ ^[0-9]{1,5}$ && $endpoint == /devtools/browser/* ]] || return 1
  fi
  AGENT_S_BROWSER_URL="http://127.0.0.1:$port"
  if [[ -n $endpoint ]]; then
    # Check the browser ID as well as the port in case a stopped browser's port was reused.
    curl -fs --max-time 0.5 "$AGENT_S_BROWSER_URL/json/version" | grep -Fq "$endpoint" || return 1
  else
    curl -fs --max-time 0.5 "$AGENT_S_BROWSER_URL/json/version" >/dev/null 2>&1 || return 1
  fi
  export AGENT_S_BROWSER_URL
}

wait_for_browser() {
  for _ in {1..30}; do
    if browser_ready; then return 0; fi
    sleep 0.25
  done
  return 1
}

if ! browser_ready; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  if [[ -n $temporary_profile ]]; then
    if [[ ${1:-} == open ]]; then
      # Start Chromium in the clone's cgroup so stopping the clone also stops its browser.
      (
        flock -w 10 9 || exit 1
        if browser_ready; then exit 0; fi
        nohup /usr/bin/chromium --headless --no-first-run --user-data-dir="$temporary_profile" \
          --remote-debugging-port=0 --remote-debugging-address=127.0.0.1 about:blank \
          </dev/null >/dev/null 2>&1 9>&- &
        wait_for_browser
      ) 9>"$RUNTIME_DIRECTORY/browser.lock" || { echo "Couldn't start the clone's browser." >&2; exit 1; }
    else
      echo "The browser is not open. Run web open <url> first (for example: web open https://example.com)." >&2
      exit 1
    fi
  elif [ "${1:-}" = open ]; then
    if ! systemctl --user start "$service"; then
      echo "Couldn't start the browser on the computer." >&2
      exit 1
    fi
  elif ! systemctl --user is-active --quiet "$service"; then
    if [[ ${AGENT_S_BROWSER_VISIBLE:-} == 1 ]]; then
      echo "The shared browser is closed. Run web --visible open <url> to open it with its existing profile." >&2
    else
      echo "The browser is not open. Run web open <url> first (for example: web open https://example.com)." >&2
    fi
    exit 1
  fi
  if ! wait_for_browser; then
    echo "Couldn't connect to Chromium's browser tools. Check the computer screen and try again." >&2
    exit 1
  fi
fi

args=()
for a in "$@"; do case "$a" in --enter) args+=(+enter) ;; --all) args+=(+all) ;; *) args+=("$a") ;; esac; done
exec node /usr/local/lib/sai/web.mjs "${args[@]}"
"""#

    /// The Playwright script behind `web`.
    public static let webScript = #"""
// The agent's browser verbs, run by /usr/local/bin/web. They drive the computer's Chromium
// through its debugging port (local to the computer only), like box's browser tools:
//   web open <url>               go to a page (opens Chromium if needed)
//   web snapshot [+all]          the page as a tree with [ref=eN] for every element you can use
//   web click <ref>              click an element
//   web type <ref> <text> [+enter]  fill a text field, optionally press Enter
//   web read                     the page's title, address and visible text
//   web key <key>                press a key in the page (Enter, Tab, Escape, PageDown, ...)
//   web back | web scroll [down|up] | web tabs
// Refs come from the latest snapshot of the page; take a new one after the page changes.
import { chromium } from '/usr/local/lib/sai/node_modules/playwright-core/index.mjs'

const CDP = process.env.AGENT_S_BROWSER_URL ?? 'http://127.0.0.1:9222'
const visible = process.env.AGENT_S_BROWSER_VISIBLE === '1'
const input = process.argv.slice(2)
const tab = visible && input[0] === '--tab' ? input.splice(0, 2)[1] ?? '' : undefined
const [command = 'snapshot', ...args] = input
const webCommand = visible ? `web --visible --tab ${tab}` : 'web'
const flag = (name) => args.includes('+' + name)
const words = args.filter((a) => !a.startsWith('+'))

function fail(message, code = 1) {
  console.error(message)
  process.exit(code)
}

async function connect() {
  try {
    return await chromium.connectOverCDP(CDP, { timeout: 5000 })
  } catch {
    fail(visible
      ? 'Could not connect to the shared Chromium browser. Use ui tree to check the window.'
      : 'The browser is not open. Run web open <url> first (for example: web open https://example.com).')
  }
}

function pages(browser) {
  return browser.contexts().flatMap((context) => context.pages())
}

// The last working tab in an agent's own browser.
function currentPage(browser) {
  return pages(browser).filter((page) => !page.url().startsWith('devtools://')).at(-1)
}

function webURL(value) {
  const url = URL.parse(value)
  return url && ['http:', 'https:'].includes(url.protocol) ? url : null
}

function withScheme(value) {
  return /^[a-z]+:\/\//i.test(value) ? value : 'https://' + value
}

// Chromium target IDs survive navigation and tab reordering. A closed tab's ID cannot
// silently select a different page, even if someone else opens a tab between commands.
async function tabID(page) {
  const session = await page.context().newCDPSession(page)
  try {
    const { targetInfo } = await session.send('Target.getTargetInfo')
    return targetInfo.targetId
  } finally {
    await session.detach().catch(() => {})
  }
}

async function sharedTabs(browser, origin) {
  const tabs = pages(browser).filter((page) => {
    const url = webURL(page.url())
    return url && (!origin || url.origin === origin)
  })
  const entries = await Promise.all(tabs.map(async (page) => {
    try {
      return { id: await tabID(page), page }
    } catch (error) {
      if (!page.isClosed()) throw error
      return null
    }
  }))
  return entries.filter(Boolean)
}

async function listSharedTabs(browser) {
  const origin = words[0] ? webURL(withScheme(words[0]))?.origin : undefined
  if (words[0] && !origin) fail('Usage: web --visible tabs [http(s) URL]', 2)
  const tabs = await sharedTabs(browser, origin)
  if (!tabs.length) console.log('No matching tabs in the shared browser.')
  for (const { id, page } of tabs) {
    const title = (await page.title().catch(() => '')).replace(/\s+/g, ' ').trim()
    console.log(`Shared tab ${id}: ${title} (${webURL(page.url())?.origin ?? 'page changed'})`)
  }
}

async function settle(page) {
  await page.waitForLoadState('domcontentloaded', { timeout: 10000 }).catch(() => {})
  await page.waitForTimeout(800)
}

async function where(page) {
  return `Now at: ${await page.title().catch(() => '')} (${page.url()})`
}

// Wrappers with no name, and noise a person never acts on.
const noise = /^\s*- (generic|group|none|presentation)( \[ref=e\d+\])?:?$/
const MAX_LINES = 400

// While a dialog is open (a compose box, a sign-in popup), only it can be used: anything behind
// it is covered. Snapshots and refs then cover just the dialog, so the agent can't pick a
// look-alike button behind it.
async function scope(page) {
  const dialogs = page.locator('[role=dialog][aria-modal=true], dialog[open]')
  const count = await dialogs.count().catch(() => 0)
  for (let i = count - 1; i >= 0; i--) {
    const dialog = dialogs.nth(i)
    if (await dialog.isVisible().catch(() => false)) return { target: dialog, dialog: true }
  }
  return { target: page, dialog: false }
}

async function snapshot(page, all) {
  const { target, dialog } = await scope(page)
  const text = (dialog ? `A dialog is open; only it is shown (${webCommand} key Escape closes it).\n` : '')
    + (await target.ariaSnapshot({ mode: 'ai' }))
  let lines = text.split('\n').map((l) => l.replace(/ \[cursor=pointer\]/g, ''))
  if (!all) lines = lines.filter((l) => !noise.test(l))
  if (lines.length > MAX_LINES) {
    const more = lines.length - MAX_LINES
    lines = lines.slice(0, MAX_LINES)
    lines.push(`… ${more} more lines. Use ${webCommand} scroll down and ${webCommand} snapshot again, or ${webCommand} read.`)
  }
  return lines.join('\n')
}

// Refs live in the page; a fresh snapshot (same page, same order) makes them resolvable here.
async function element(page, ref) {
  if (!/^e\d+$/.test(ref ?? '')) fail(`Expected a ref like e12 from ${webCommand} snapshot, got "${ref ?? ''}"`, 2)
  await (await scope(page)).target.ariaSnapshot({ mode: 'ai' })
  const locator = page.locator(`aria-ref=${ref}`)
  if ((await locator.count()) === 0) fail(`No element ${ref} on the page now. Run ${webCommand} snapshot to get fresh refs.`)
  return locator
}

async function main() {
  if (visible) {
    if (command === 'open' || command === 'tabs') {
      if (tab !== undefined) fail('Use web --visible open <url> or web --visible tabs [url] without --tab.', 2)
    } else if (!tab) {
      fail('Choose a tab with web --visible tabs [url], then run web --visible --tab <id> <command>.', 2)
    }
  }
  if (command === 'open') {
    if (!words[0]) fail('Usage: web open <url>', 2)
    const url = withScheme(words[0])
    if (visible && !webURL(url)) fail('Use an HTTP or HTTPS URL in the shared browser.', 2)
    const browser = await connect()
    const page = (visible ? undefined : currentPage(browser)) ?? (await browser.contexts()[0].newPage())
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 30000 }).catch((e) => fail(`Could not open ${url}: ${e.message}`))
    if (visible || process.env.AGENT_S_BROWSER_FOREGROUND === '1') await page.bringToFront()
    await settle(page)
    if (visible) {
      const id = await tabID(page)
      console.log(`Opened shared tab ${id}. ${await where(page)}. Run web --visible --tab ${id} snapshot to inspect it.`)
    } else {
      console.log(`${await where(page)}. ${process.env.AGENT_S_BROWSER_FOREGROUND === '1' ? 'Run ui tree to inspect the window.' : 'Run web snapshot to see the page.'}`)
    }
    return
  }

  const browser = await connect()
  if (visible && command === 'tabs') return listSharedTabs(browser)
  const page = visible
    ? (await sharedTabs(browser)).find(({ id }) => id === tab)?.page
    : currentPage(browser)
  if (!page) {
    fail(visible
      ? 'That shared tab is unavailable. Run web --visible tabs [url] to find it again.'
      : 'No page is open. Run web open <url> first.')
  }
  if (visible) {
    await page.bringToFront()
    console.log(`Using shared browser tab ${tab}.`)
  }

  switch (command) {
    case 'snapshot':
      console.log(await where(page))
      console.log(await snapshot(page, flag('all')))
      break
    case 'read': {
      const text = await page.evaluate(() => document.body?.innerText ?? '')
      const clipped = text.length > 8000 ? text.slice(0, 8000) + `\n… (more below; ${webCommand} scroll down then ${webCommand} read)` : text
      console.log(`${await where(page)}\n\n${clipped}`)
      break
    }
    case 'click': {
      const target = await element(page, words[0])
      await target.click({ timeout: 8000 }).catch((e) => {
        const covered = /intercepts pointer events|not visible|outside of the viewport/.test(e.message)
        fail(`FAILED: could not click ${words[0]}${covered ? ' because something covers it (often an open dialog)' : ''}. Nothing was clicked. Run ${webCommand} snapshot and pick a ref from what it shows.`)
      })
      await settle(page)
      console.log(`Clicked ${words[0]}. ${await where(page)}. Run ${webCommand} snapshot to see the result.`)
      break
    }
    case 'type': {
      const target = await element(page, words[0])
      const text = words.slice(1).join(' ')
      await target.fill(text, { timeout: 10000 }).catch(async () => {
        await target.click({ timeout: 5000 })
        await page.keyboard.type(text, { delay: 20 })
      })
      if (flag('enter')) {
        await target.press('Enter')
        await settle(page)
      }
      console.log(`Typed into ${words[0]}${flag('enter') ? ' and pressed Enter' : ''}. ${await where(page)}`)
      break
    }
    case 'key':
      if (!words[0]) fail('Usage: web key <key>   (Enter, Tab, Escape, PageDown, Control+a, ...)', 2)
      await page.keyboard.press(words[0])
      await settle(page)
      console.log(`Pressed ${words[0]}. ${await where(page)}`)
      break
    case 'back':
      await page.goBack({ timeout: 15000 }).catch(() => {})
      await settle(page)
      console.log(await where(page))
      break
    case 'scroll':
      await page.mouse.wheel(0, words[0] === 'up' ? -700 : 700)
      await page.waitForTimeout(600)
      console.log(`Scrolled ${words[0] === 'up' ? 'up' : 'down'}. Run ${webCommand} snapshot to see what is visible.`)
      break
    case 'tabs': {
      for (const [i, p] of pages(browser).entries()) console.log(`${i + 1}. ${await p.title()} (${p.url()})`)
      break
    }
    default:
      fail(`Unknown command "${command}". Use: web open <url> | web snapshot | web click <ref> | web type <ref> <text> [--enter] | web read | web key <key> | web back | web scroll [down|up] | web tabs`, 2)
  }
}

// Disconnect without closing the browser.
main().then(() => process.exit(0), (e) => fail(e.message ?? String(e)))
"""#

    /// Refresh the guest scripts and unit definitions without changing the desktop session.
    public static var installScriptsCommand: String {
        func put(_ content: String, _ path: String, _ mode: String) -> String {
            let data = Data(content.utf8).base64EncodedString()
            return "sudo mkdir -p \((path as NSString).deletingLastPathComponent) && echo \(data) | base64 -d | sudo tee \(path) >/dev/null && sudo chmod \(mode) \(path)"
        }
        return [
            put(ui, uiPath, "755"), put(uiScript, uiScriptPath, "644"),
            put(uiAction, uiActionPath, "755"), put(desktopLease, desktopLeasePath, "755"),
            put(desktopLauncher, desktopLauncherPath, "755"),
            put(GuestClipboard.supervisor, GuestClipboard.supervisorPath, "755"),
            put(web, webPath, "755"), put(webScript, webScriptPath, "644"),
            put(browserLauncher, browserLauncherPath, "755"),
            put(browserService, "/etc/systemd/user/\(browserServiceName)", "644"),
            put(backgroundBrowserLauncher, backgroundBrowserLauncherPath, "755"),
            put(backgroundBrowserService, "/etc/systemd/user/\(backgroundBrowserServiceName).service", "644"),
            installStreamingPlugin,
            migrateWorkspaceInstructions,
            GuestDiskSpace.installCommand,
            #"XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" systemctl --user daemon-reload"#,
        ].joined(separator: " && ")
    }

    private static var installStreamingPlugin: String {
        let data = Data(DeepSeekStreamingPlugin.source.utf8).base64EncodedString()
        return "mkdir -p ~/.dsh && echo \(data) | base64 -d > ~/.dsh/\(DeepSeekStreamingPlugin.filename)"
    }

    private static var migrateWorkspaceInstructions: String {
        let quotes = [Harness.codex, .deepSeek].map { harness in
            let instructions = AgentInstructions.baseText(for: harness, sharedSandbox: false)
            return "'" + instructions.replacingOccurrences(of: "'", with: "'\\''") + "'"
        }
        return #"""
        if [[ -f ~/work/AGENTS.md && ! -L ~/work/AGENTS.md ]] &&
           { cmp -s ~/work/AGENTS.md <(printf '%s\n' \#(quotes[0])) ||
             cmp -s ~/work/AGENTS.md <(printf '%s\n' \#(quotes[1])); }; then
          mkdir -p ~/.agent-s && mv -n ~/work/AGENTS.md ~/.agent-s/workspace-instructions.backup
        fi
        """#
    }

    public static let installTimeoutSeconds = 300

    public static let startClipboardCommand = GuestClipboard.startCommand

    public static var installCommand: String {
        let commands = [GuestSetup.ensureNodeCommand(asRoot: false), GuestSetup.ensureBaseHarnessesCommand(asRoot: false),
                        installScriptsCommand, desktopLaunchDependencies, playwright, clipboard, terminal, installPinnedDeepSeek]
        return boundedInstallation(commands.joined(separator: " && "))
    }

    private static func boundedInstallation(_ command: String) -> String {
        """
        /usr/bin/timeout --kill-after=5s \(installTimeoutSeconds)s /bin/bash -s <<'AGENT_S_TOOL_INSTALL'
        \(command)
        AGENT_S_TOOL_INSTALL
        """
    }

    private static let desktopLaunchDependencies =
        "(command -v gio >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q libglib2.0-bin >/dev/null 2>&1)"

    /// The terminal used to sign in to harness accounts from the guest desktop.
    private static let terminal = "(command -v xterm >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q xterm >/dev/null 2>&1)"

    /// A completed check requests an update only when the installed versions are unsuitable.
    public static let deepSeekUpdateRequiredStatus: Int32 = 65

    public static var deepSeekReadyCommand: String {
        """
        /usr/bin/timeout --kill-after=2s 8s /bin/bash -s <<'AGENT_S_TOOL_CHECK'
        if \(GuestSetup.nodeReadyCommand) && \(deepSeekVersionCheck); then
          exit 0
        fi
        exit \(deepSeekUpdateRequiredStatus)
        AGENT_S_TOOL_CHECK
        """
    }

    /// Repairs the runtime on an existing guest without restarting its desktop.
    public static var installDeepSeekCommand: String {
        boundedInstallation("\(GuestSetup.ensureNodeCommand(asRoot: false)) && \(installPinnedDeepSeek)")
    }

    private static var deepSeekVersionCheck: String {
        #"(dsh_version=$(dsh --version 2>/dev/null) && [ "$dsh_version" = '\#(DeepSeekCommand.version)' ])"#
    }

    private static var installPinnedDeepSeek: String {
        "(\(deepSeekVersionCheck) || (sudo npm install -g --engine-strict @deepseek-ai/dsh@\(DeepSeekCommand.version)"
            + " && \(deepSeekVersionCheck)))"
    }

    /// Playwright's library (no bundled browsers) for `web`, installed once per version.
    static var playwright: String {
        "(grep -qs '\"version\": \"\(playwrightVersion)\"' /usr/local/lib/sai/node_modules/playwright-core/package.json"
            + " || (cd /usr/local/lib/sai && sudo npm install --no-audit --no-fund --silent playwright-core@\(playwrightVersion) >/dev/null 2>&1))"
    }

    private static let clipboard =
        "(command -v spice-vdagent >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q spice-vdagent >/dev/null 2>&1)"
}
