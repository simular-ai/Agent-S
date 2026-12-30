// Run with Node 24+ against the packaged MacRuntime directory. No desktop input.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const entry = pathToFileURL(resolve(process.argv[2], 'mac-ui.mts'))
const { Machine, AccessibilityTree, BoundingBox, Button, Coordinate, Direction, keyFromString } =
  createRequire(entry)('@simular-ai/simulang-js')
const events = []
const app = { pid: 42, enableAccessibility() {} }
Machine.local = () => ({
  foregroundApp: () => app,
  moveMouse: (...args) => events.push(['move', ...args]),
  mouseButton: (...args) => events.push(['button', ...args]),
  key: (...args) => events.push(['key', ...args]),
  keyUnicode: (...args) => events.push(['unicode', ...args]),
  typeText: text => events.push(['text', text]),
})
AccessibilityTree.fromInstance = instance => {
  assert.equal(instance, app)
  return {
    snapshot: () => ({}),
    setValue() { throw Error('Force pointer fallback') },
    getBounds: () => new BoundingBox(-120, 50, -20, 90),
  }
}
process.argv = [process.execPath, entry.pathname, 'type', '2', 'Sample']
await import(entry.href)
assert.deepEqual(events, [
  ['move', -70, 70, Coordinate.Abs],
  ['button', Button.Left, Direction.Click],
  ['key', keyFromString('Meta'), Direction.Press],
  ['unicode', 'a', Direction.Click],
  ['key', keyFromString('Meta'), Direction.Release],
  ['text', 'Sample'],
])
