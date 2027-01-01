/// Adapts the pinned DeepSeek Harness's Cordis events to the app: lines on stdout for headless turns
/// in the sandbox, JSON-RPC notifications for the SDK runtime on the Mac (`AGENT_S_SDK=1`).
public enum DeepSeekStreamingPlugin {
    public static let filename = "agent-s-stream.mjs"

    public static let source = #"""
    import { createHash, randomUUID } from 'node:crypto'
    import { constants } from 'node:fs'
    import { open, realpath } from 'node:fs/promises'
    import { createInterface } from 'node:readline'

    export const name = 'agent-s-live-text'

    export function apply(ctx) {
      let rootAgent
      // In SDK mode stdout carries JSON-RPC frames, so live text travels as notifications and steering
      // uses session/prompt. Headless mode keeps the line protocol on stdout and stdin.
      const sdk = process.env.AGENT_S_SDK === '1'
      const write = sdk
        ? event => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', method: 'agent_s/stream', params: event }) + '\n')
        : event => process.stdout.write(JSON.stringify(event) + '\n')
      const announceSteering = !sdk && process.env.AGENT_S_STEERING === '1' ? setupSteering(ctx, write) : null
      if (!sdk && process.env.AGENT_S_DSH_PROMPT_IMAGES) attachPromptImages(ctx, process.env.AGENT_S_DSH_PROMPT_IMAGES)

      ctx.on('agent/assistant-stream', ({ agent, frame }) => {
        if (!rootAgent) {
          if (frame.type !== 'start' || agent.session.header.origin === 'subagent') return
          rootAgent = agent
        }
        if (agent !== rootAgent) return

        const id = frame.attemptId
        if (frame.type === 'start') {
          write({ type: 'agent_s_text_stream', id })
          announceSteering?.(agent, frame.turn)
        } else if (frame.type === 'chunk' && frame.chunk.type === 'text-delta' && frame.chunk.text !== '') {
          write({ type: 'agent_s_text_delta', id, text: frame.chunk.text })
        } else if (frame.type === 'end') {
          let text = ''
          if (frame.outcome.kind === 'committed' && frame.outcome.eventType === 'assistant/message') {
            const event = agent.session.eventAt(frame.outcome.seq)
            if (event?.type === 'assistant/message') {
              text = event.data.message.content
                .filter(block => block.type === 'text')
                .map(block => block.text)
                .join('')
            }
          }
          // The committed text replaces the provisional reply. Remove any text from a failed attempt.
          write({ type: 'agent_s_text_snapshot', id, text })
        }
      })
    }

    function attachPromptImages(ctx, manifest) {
      const entries = JSON.parse(manifest)
      const stagedPath = /^\/home\/\#(GuestSetup.user)\/work\/agent-s-attachments\/[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\/\d+\/([^/\0]+)$/i
      if (!Array.isArray(entries) || entries.length === 0 || entries.some(entry => {
        const filename = typeof entry?.path === 'string' && stagedPath.exec(entry.path)?.[1]
        return !filename || filename === '.' || filename === '..'
          || typeof entry.sha256 !== 'string' || !/^[\da-f]{64}$/.test(entry.sha256)
      })) throw new Error('Invalid Sandbox image attachment manifest.')

      let pending = true
      ctx.on('agent/pre-step', async ({ agent, messages, step, signal }, next) => {
        const decision = await next()
        if (!pending || decision.kind !== 'enter' || step !== 1
          || agent.session.header.origin === 'subagent' || signal.aborted) return decision
        const userMessage = messages.find(message => message.source.kind === 'user')
        if (!userMessage || !decision.messages.some(message => message.id === userMessage.id)) return decision

        // The pinned headless runner creates a text-only prompt. Add the images before that same
        // message is persisted, so it keeps its original ID and later steering stays text-only.
        pending = false
        const store = ctx.get('attachments')
        if (!store) throw new Error('Sandbox image attachment storage is unavailable.')
        const { maxImageBytes, maxImagesPerMessage, maxMessageImageBytes } = store.imageLimits
        if (entries.length > maxImagesPerMessage) throw new Error('Too many images in the Sandbox attachment batch.')
        let remainingBytes = Math.min(\#(DeepSeekPromptImage.maximumBatchBytes), maxMessageImageBytes)
        const inputs = []
        for (const { path, sha256 } of entries) {
          signal.throwIfAborted()
          const data = await readPromptImage(path, Math.min(remainingBytes, maxImageBytes))
          if (createHash('sha256').update(data).digest('hex') !== sha256) {
            throw new Error('Sandbox image attachment changed after staging.')
          }
          inputs.push({ data, mediaType: imageMediaType(data) })
          remainingBytes -= data.length
        }
        signal.throwIfAborted()
        const attachments = await store.saveImages(inputs)
        signal.throwIfAborted()
        const images = attachments.map(attachment => ({ type: 'image', attachment }))
        return {
          ...decision,
          messages: decision.messages.map(message => message.id === userMessage.id
            ? { ...message, content: [...message.content, ...images] }
            : message),
        }
      })
    }

    async function readPromptImage(path, maxBytes) {
      if (await realpath(path) !== path) throw new Error('Invalid Sandbox image attachment path.')
      const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
      try {
        const stat = await file.stat()
        if (!stat.isFile() || stat.size < 1) throw new Error('Invalid Sandbox image attachment file.')
        if (stat.size > maxBytes) throw new Error('Sandbox image attachment batch exceeds the byte limit.')
        const data = Buffer.alloc(stat.size)
        let offset = 0
        while (offset < data.length) {
          const { bytesRead } = await file.read(data, offset, data.length - offset, null)
          if (bytesRead === 0) throw new Error('Sandbox image attachment changed while being read.')
          offset += bytesRead
        }
        if ((await file.read(Buffer.alloc(1), 0, 1, null)).bytesRead !== 0) {
          throw new Error('Sandbox image attachment changed while being read.')
        }
        return data
      } finally {
        await file.close()
      }
    }

    function imageMediaType(data) {
      if (data.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
        return 'image/png'
      }
      if (data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff) return 'image/jpeg'
      const signature = data.toString('latin1', 0, 6)
      if (signature === 'GIF87a' || signature === 'GIF89a') return 'image/gif'
      if (signature.startsWith('RIFF') && data.toString('latin1', 8, 12) === 'WEBP') return 'image/webp'
      throw new Error('Unsupported Sandbox image attachment format.')
    }

    function setupSteering(ctx, write) {
      let rootAgent
      let activeTurn
      let announced = false
      let finished = false
      let disconnected = false
      let disposed = false
      const pending = new Map()
      const result = (id, accepted) => write({ type: 'agent_s_steer_result', id, accepted })
      const announce = (agent, number) => {
        if (announced || disconnected || finished || !Number.isInteger(number)) return
        rootAgent ??= agent
        if (agent !== rootAgent) return
        announced = true
        activeTurn = { agent, number }
        write({ type: 'agent_s_steer_ready' })
      }
      const stdin = process.stdin
      const input = createInterface({ input: stdin, crlfDelay: Infinity })
      const appReady = ctx.get('appReady')
      const exit = ctx.get('appExit')
      let cancelReady
      let shutdownTimer
      const disconnect = () => {
        if (disposed || disconnected || finished) return
        disconnected = true
        cancelReady = appReady.onReady(() => {
          if (disposed || finished) return
          if (rootAgent?.status !== 'running') {
            exit(130)
            return
          }
          // Give the headless runner time to flush the cancelled turn before forcing teardown.
          shutdownTimer = setTimeout(() => exit(130), 1_000).unref()
          try {
            rootAgent.cancel({ kind: 'user' })
          } catch {
            exit(130)
          }
        })
      }
      stdin.once('end', disconnect)
      stdin.once('close', disconnect)
      if (stdin.readableEnded || stdin.destroyed) queueMicrotask(disconnect)
      ctx.effect(() => () => {
        disposed = true
        cancelReady?.()
        clearTimeout(shutdownTimer)
        stdin.off('end', disconnect)
        stdin.off('close', disconnect)
        input.close()
      })

      // Identify the headless root before it sends its first model request.
      ctx.on('agent/status', ({ agent, status }) => {
        if (!rootAgent && status === 'running' && agent.session.header.origin !== 'subagent') rootAgent = agent
      })

      input.on('line', line => {
        let request
        try { request = JSON.parse(line) } catch { return }
        if (request?.type !== 'agent_s_steer' || typeof request.id !== 'string'
          || !request.id || request.id.length > 128) return
        const { id, text } = request
        const agent = activeTurn?.agent
        if (disconnected || !agent || agent.status !== 'running' || typeof text !== 'string'
          || !text.trim() || Buffer.byteLength(text, 'utf8') > 65_536) {
          result(id, false)
          return
        }
        const message = { id: randomUUID(), role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text }] }
        pending.set(message.id, id)
        try {
          // Inject into the next step of the running turn without waking a new turn.
          agent.inject(message)
        } catch {
          pending.delete(message.id)
          result(id, false)
        }
      })

      ctx.on('session/event', (session, event) => {
        if (session !== rootAgent?.session) return
        if (event.type === 'turn/start') announce(rootAgent, event.data.turn)
        if (event.type === 'turn/end') finished = true
        if (!activeTurn) return
        if (event.type === 'user/message') {
          const id = pending.get(event.data.id)
          if (pending.delete(event.data.id)) result(id, true)
        } else if (event.type === 'turn/end' && event.data.turn === activeTurn.number) {
          const { agent } = activeTurn
          activeTurn = undefined
          const uncommitted = [...pending]
          pending.clear()
          for (const [, id] of uncommitted) result(id, false)
          if (uncommitted.length) {
            // The Session cannot append while publishing turn/end. Remove any leftovers after it returns.
            queueMicrotask(() => {
              for (const [messageId] of uncommitted) agent.inbox.remove(messageId)
            })
          }
        }
      })

      return announce
    }
    """#
}
