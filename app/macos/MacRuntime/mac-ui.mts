// The Mac's front window through its accessibility tree, run by `mac`.
// Refs number the elements in tree order, so they stay valid until the window changes.
import {
  AccessibilityTree, Instance, Machine, Button, Direction, Coordinate,
  type AccessibilityNodeJs,
  keyFromString, ariaRoleToString,
} from '@simular-ai/simulang-js'

const [command = 'tree', ...args] = process.argv.slice(2)

const machine = Machine.local()

function tree() {
  const app = machine.foregroundApp()
  try { app.enableAccessibility() } catch {}
  const pid = app.pid
  if (pid == null) throw new Error('The foreground app has no process ID.')
  return { app, pid, t: AccessibilityTree.fromInstance(app) }
}

// Roles a person would act on, even without a name.
const actionable = new Set(['button', 'link', 'textbox', 'searchbox', 'combobox', 'checkbox', 'radio',
  'switch', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option', 'slider', 'spinbutton'])

function accessibleName(node: AccessibilityNodeJs): string {
  return String(node.name || node.description || '').replace(/\s+/g, ' ').trim()
}

function print(all: boolean, context = tree(), root: any = context.t.snapshot(true)): string {
  const { t, app, pid } = context
  const lines: string[] = [`Window: ${t.windowTitle}`]
  const walk = (node: any, depth: number) => {
    const role = ariaRoleToString(node.role)
    const name = accessibleName(node).slice(0, 100)
    const value = String(node.value || '').replace(/\s+/g, ' ').trim().slice(0, 60)
    const show = all || name || value || actionable.has(role)
    let next = depth
    if (show && node.refId !== undefined) {
      const parts = [`${'  '.repeat(Math.min(depth, 12))}- ${role}`]
      if (name) parts.push(`"${name}"`)
      if (value && value !== name) parts.push(`value="${value}"`)
      if (node.isEnabled === false) parts.push('[disabled]')
      parts.push(`[ref=${node.refId}]`)
      lines.push(parts.join(' '))
      next = depth + 1
    }
    for (const child of node.children || []) walk(child, next)
  }
  walk(root, 0)
  if (lines.length === 1) {
    lines.push('(The front app shows no window. Open one with mac open <App>, or click into it, then run mac tree again.)')
  }
  try {
    const windows = app.windows()
    if (windows.length === 1 && windows[0].title.trim()) {
      lines.splice(1, 0, `Plan window (PID ${pid}): ${windows[0].title}`)
    }
  } catch {} // A plan window is optional for ordinary tree reads.
  const max = 400
  if (lines.length > max) {
    return lines.slice(0, max).join('\n') + `\n… ${lines.length - max} more elements not shown. Act on what is shown, or narrow the window first.`
  }
  return lines.join('\n')
}

// Include only current refs. A removed control must never become a suggested target.
async function changes(before: string, pid: number) {
  try {
    for (const delay of [0, 60, 140]) {
      if (delay) await new Promise(resolve => setTimeout(resolve, delay))
      const current = tree()
      if (current.pid !== pid) break
      const after = print(false, current)
      if (before === after) continue
      const old = new Set(before.split('\n'))
      const rows = after.split('\n').filter(line => !old.has(line) && line.includes('[ref='))
      console.log(after.split('\n')[0])
      if (!rows.length) break
      console.log('Changed controls (partial snapshot):')
      console.log(rows.slice(0, 30).join('\n'))
      return
    }
  } catch {} // Observation failure must never cause a successful action to be replayed.
  console.log('No usable updated refs. Inspect mac tree before continuing.')
}

function ref(value: string | undefined): number {
  const n = Number(value)
  if (!Number.isInteger(n) || n < 0) {
    console.error(`Expected a ref number from mac tree, got "${value ?? ''}"`)
    process.exit(2)
  }
  return n
}

function pointerClick(t: AccessibilityTree, n: number) {
  const b = t.getBounds(n)
  const x = (b.left + b.right) / 2, y = (b.top + b.bottom) / 2
  if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error("Invalid accessibility bounds.")
  machine.moveMouse(Math.round(x), Math.round(y), Coordinate.Abs)
  machine.mouseButton(Button.Left, Direction.Click)
}

const names: Record<string, string> = { cmd: 'Meta', command: 'Meta', ctrl: 'Control', control: 'Control',
  alt: 'Alt', opt: 'Alt', option: 'Alt', shift: 'Shift', return: 'Return', enter: 'Return', tab: 'Tab',
  esc: 'Escape', escape: 'Escape', backspace: 'Backspace', delete: 'Delete', space: 'Space',
  up: 'UpArrow', down: 'DownArrow', left: 'LeftArrow', right: 'RightArrow',
  home: 'Home', end: 'End', pageup: 'PageUp', pagedown: 'PageDown' }

function press(combo: string) {
  const parts = combo.split('+').filter(Boolean)
  const main = parts.pop() ?? ''
  const mods = parts.map((p) => keyFromString(names[p.toLowerCase()] ?? p))
  for (const m of mods) machine.key(m, Direction.Press)
  try {
    if (main.length === 1) machine.keyUnicode(main.toLowerCase(), Direction.Click)
    else machine.key(keyFromString(names[main.toLowerCase()] ?? main), Direction.Click)
  } finally {
    for (const m of mods.reverse()) machine.key(m, Direction.Release)
  }
}

type Selector = { role: string, name: string, value?: string }
type Step = { action: 'click', target: Selector, expect: Selector }
  | { action: 'fill', target: Selector, text: string }
type Plan = { pid: number, window: string, steps: Step[] }

function fields(value: unknown, required: string[], optional: string[] = []): value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const keys = Object.keys(value)
  return required.every(key => keys.includes(key)) && keys.every(key => required.includes(key) || optional.includes(key))
}

function selector(value: unknown, allowsValue = false): value is Selector {
  return fields(value, ['role', 'name'], allowsValue ? ['value'] : [])
    && typeof value.role === 'string' && /^[a-z][a-z0-9]*$/.test(value.role)
    && typeof value.name === 'string' && value.name.trim().length > 0
    && (value.value === undefined || typeof value.value === 'string')
}

function parsePlan(): Plan {
  const usage = 'Expected one JSON plan with a positive pid, a window title, and 1–8 click or fill steps.'
  if (args.length !== 1 || args[0].length > 16_384) throw new Error(usage)
  let plan: unknown
  try { plan = JSON.parse(args[0]) } catch { throw new Error(usage) }
  if (!fields(plan, ['pid', 'window', 'steps']) || typeof plan.pid !== 'number'
    || !Number.isSafeInteger(plan.pid) || plan.pid <= 0
    || typeof plan.window !== 'string' || !plan.window.trim()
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

function matchingNodes(root: AccessibilityNodeJs, selector: Selector): AccessibilityNodeJs[] {
  const matches: AccessibilityNodeJs[] = []
  const pending = [root]
  while (pending.length && matches.length < 2) {
    const node = pending.pop()!
    if (ariaRoleToString(node.role) === selector.role && accessibleName(node) === selector.name) matches.push(node)
    for (const child of node.children || []) pending.push(child)
  }
  return matches
}

function observed(root: AccessibilityNodeJs, expected: Selector): boolean {
  const matches = matchingNodes(root, expected)
  if (matches.length > 1) throw new Error('The expected control matches more than one element.')
  return matches.length === 1 && (expected.value === undefined || matches[0].value === expected.value)
}

function checkPlanWindow(plan: Plan) {
  const front = machine.foregroundApp()
  if (front.pid !== plan.pid) throw new Error('The front app does not match the plan.')
  const windows = front.windows()
  if (windows.length !== 1 || windows[0].title !== plan.window) {
    throw new Error('The front app must have one visible window with the title in the plan.')
  }
  for (const parent of [process.env.AGENT_S_MAC_COMMAND_PID, process.env.AGENT_S_MAC_PLAN_PID]) {
    if (parent) {
      try { process.kill(Number(parent), 0) } catch { throw new Error('The Mac command was cancelled.') }
    }
  }
  return windows[0]
}

function planSnapshot(plan: Plan) {
  const scoped = AccessibilityTree.fromWindow(checkPlanWindow(plan))
  const root = scoped.snapshot(true)
  checkPlanWindow(plan)
  return { scoped, root }
}

async function runPlan(plan: Plan) {
  try { machine.foregroundApp().enableAccessibility() } catch {}
  let verified = 0
  for (const [index, step] of plan.steps.entries()) {
    let attempted = false
    try {
      const { scoped, root } = planSnapshot(plan)
      const matches = matchingNodes(root, step.target)
      const target = matches[0]
      if (matches.length !== 1 || target.isEnabled !== true || target.refId === undefined) {
        throw new Error('The target must identify one enabled accessibility control.')
      }
      const expected = step.action === 'fill' ? { ...step.target, value: step.text } : step.expect
      const alreadyObserved = observed(root, expected)
      if (step.action === 'click' && alreadyObserved) {
        throw new Error('The expected result is already present before the click.')
      }
      if (!alreadyObserved) {
        checkPlanWindow(plan)
        attempted = true
        if (step.action === 'click') scoped.activate(target.refId)
        else scoped.setValue(target.refId, step.text)

        const deadline = performance.now() + 1500
        while (!observed(planSnapshot(plan).root, expected)) {
          if (performance.now() >= deadline) throw new Error('The expected result did not appear.')
          await new Promise(resolve => setTimeout(resolve, 100))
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
  case 'check-runtime':
    for (const method of [
      AccessibilityTree.fromInstance, AccessibilityTree.fromWindow, machine.foregroundApp,
      Instance.prototype.windows, Instance.prototype.enableAccessibility,
      machine.key, machine.keyUnicode, machine.typeText, machine.moveMouse, machine.mouseButton,
      machine.screenshot, machine.scroll,
      keyFromString, ariaRoleToString,
    ]) {
      if (typeof method !== 'function') throw new Error('Incompatible Simulang API')
    }
    console.log('Mac automation runtime OK')
    break
  case 'gui_plan': {
    let plan: Plan
    try { plan = parsePlan() } catch (error) {
      console.error(error instanceof Error ? error.message : 'Invalid GUI plan.')
      process.exit(2)
    }
    await runPlan(plan)
    break
  }
  case 'tree':
    console.log(print(args.includes('+all')))
    break
  case 'click': {
    const observe = args[0] === '+changes'
    if (observe) args.shift()
    const context = tree()
    const { t, pid } = context
    const root = t.snapshot(true)
    const before = observe ? print(false, context, root) : ''
    const n = ref(args[0])
    try { t.activate(n) } catch { pointerClick(t, n) }
    console.log(`Clicked ref ${n}.`)
    if (observe) await changes(before, pid)
    break
  }
  case 'type': {
    const observe = args[0] === '+changes'
    if (observe) args.shift()
    const context = tree()
    const { t, pid } = context
    const root = t.snapshot(true)
    const before = observe ? print(false, context, root) : ''
    const n = ref(args[0])
    const enter = args.includes('+enter')
    const text = args.slice(1).filter((a) => a !== '+enter').join(' ')
    try { t.setValue(n, text) } catch {
      pointerClick(t, n)
      press('cmd+a')
      machine.typeText(text)
    }
    if (enter) press('return')
    console.log(`Typed into ref ${n}${enter ? ' and pressed Return' : ''}.`)
    if (observe) await changes(before, pid)
    break
  }
  case 'key':
    for (const combo of args) press(combo)
    console.log(`Pressed ${args.join(' ')}.`)
    break
  default:
    console.error(`Unknown command "${command}". Use: mac apps | mac open <App> [url] | mac tree | mac click <ref> | mac type <ref> <text> [--enter] | mac key <keys> | mac screenshot | mac gui_plan '<json>'`)
    process.exit(2)
}
