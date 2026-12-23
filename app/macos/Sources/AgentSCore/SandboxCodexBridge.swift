/// Runs inside the guest alongside Codex App Server. Translates its JSON-RPC stream to
/// the turn events Agent S already consumes over SSH.
enum SandboxCodexBridge {
    static let source = #"""
    const { spawn } = require("node:child_process");
    const { createInterface } = require("node:readline");

    const [resume, prompt, selectedModel, thinkingLevel, account, ...args] = process.argv.slice(1);
    const server = spawn("codex", args, { stdio: ["pipe", "pipe", "inherit"] });
    const commands = createInterface({ input: process.stdin });
    const replies = createInterface({ input: server.stdout });
    const pending = new Map();
    const earlyEvents = [];
    let nextID = 0;
    let threadID, turnID, usage, completion;
    let steering = false;
    let closed = false;

    function emit(type, fields = {}) {
      process.stdout.write(JSON.stringify({ type, ...fields }) + "\n");
    }

    function write(message) {
      server.stdin.write(JSON.stringify(message) + "\n");
    }

    function request(method, params) {
      return new Promise((resolve, reject) => {
        const id = ++nextID;
        const timeout = setTimeout(() => {
          pending.delete(id);
          reject(new Error("Codex did not respond to " + method + "."));
        }, 15000);
        pending.set(id, { resolve, reject, timeout });
        write({ id, method, params });
      });
    }

    async function result(method, params) {
      const reply = await request(method, params);
      if (reply.error) throw new Error(reply.error.message);
      return reply.result;
    }

    function close(status) {
      if (closed) return;
      closed = true;
      process.exitCode = status;
      for (const reply of pending.values()) {
        clearTimeout(reply.timeout);
        reply.reject(new Error("The Codex connection closed."));
      }
      pending.clear();
      commands.close();
      process.stdin.pause();
      server.stdin.end();
      // Give Codex time to flush the saved thread before the service exits.
      const deadline = setTimeout(() => server.kill("SIGKILL"), 5000);
      deadline.unref();
    }

    function fail(error) {
      if (closed) return;
      emit("turn.failed", { error: { message: error.message } });
      close(1);
    }

    function finish() {
      if (!completion || steering || closed) return;
      if (completion.status === "completed") {
        emit("turn.completed", { usage });
        close(0);
      } else {
        fail(new Error(completion.error?.message ?? "The Codex turn " + completion.status + "."));
      }
    }

    function event(method, params) {
      if (closed || !threadID || params.threadId !== threadID) return;
      // A fast turn can publish items in the same read as the turn/start response.
      if (!turnID) {
        earlyEvents.push([method, params]);
        return;
      }
      if ((params.turnId ?? params.turn?.id) !== turnID) return;
      const item = params.item;
      if (method === "item/started" && item?.type === "commandExecution") {
        emit("item.started", { item: {
          id: item.id, type: "command_execution", command: item.command, description: item.description
        } });
      } else if (method === "item/completed" && item?.type === "commandExecution") {
        const exitCode = item.exitCode ?? (item.status === "completed" ? 0 : 1);
        emit("item.completed", { item: {
          id: item.id, type: "command_execution", exit_code: exitCode, aggregated_output: item.aggregatedOutput
        } });
      } else if (method === "item/completed" && item?.type === "agentMessage") {
        emit("item.completed", { item: { id: item.id, type: "agent_message", text: item.text } });
      } else if (method === "thread/tokenUsage/updated" && params.tokenUsage?.last) {
        const last = params.tokenUsage.last;
        usage = { input_tokens: last.inputTokens, output_tokens: last.outputTokens };
      } else if (method === "turn/completed") {
        completion = params.turn;
        finish();
      }
    }

    replies.on("line", line => {
      try {
        const message = JSON.parse(line);
        if (message.method) {
          if (message.id !== undefined) {
            write({ id: message.id, error: { code: -32601, message: "Agent S does not allow this request." } });
          } else {
            event(message.method, message.params ?? {});
          }
        } else {
          const reply = pending.get(message.id);
          if (!reply) return;
          pending.delete(message.id);
          clearTimeout(reply.timeout);
          reply.resolve(message);
        }
      } catch (error) {
        fail(error);
      }
    });

    commands.on("line", async line => {
      let message;
      try { message = JSON.parse(line); } catch { return; }
      const { type, id, text } = message ?? {};
      if (closed || type !== "agent_s_steer" || typeof id !== "string" || typeof text !== "string") return;
      if (!turnID || completion || steering) {
        emit("agent_s_steer_result", { id, accepted: false });
        return;
      }
      steering = true;
      try {
        const reply = await request("turn/steer", {
          threadId: threadID, expectedTurnId: turnID, input: [{ type: "text", text, text_elements: [] }]
        });
        if (reply.error || reply.result?.turnId === turnID) {
          emit("agent_s_steer_result", { id, accepted: !reply.error });
        } else {
          emit("agent_s_steer_unconfirmed", { id });
        }
      } catch {
        // A timed-out write or response might still have reached Codex.
        if (!closed) emit("agent_s_steer_unconfirmed", { id });
      } finally {
        steering = false;
        finish();
      }
    });

    commands.on("close", () => {
      if (!closed) fail(new Error("The connection to Agent S closed."));
    });
    server.on("error", fail);
    server.stdin.on("error", fail);
    server.on("close", () => {
      if (!closed) fail(new Error("Codex App Server exited before finishing the turn."));
    });

    async function modelCatalog() {
      const models = [], cursors = new Set();
      let cursor;
      do {
        const page = await result("model/list", { includeHidden: false, cursor });
        models.push(...page.data);
        cursor = page.nextCursor;
        if (cursor && cursors.has(cursor)) throw new Error("Codex repeated a page in its model list.");
        if (cursor) cursors.add(cursor);
      } while (cursor);
      return models;
    }

    async function turnSettings(cwd) {
      let model = selectedModel || undefined;
      let effort = thinkingLevel || undefined;
      if (account && resume && (!model || !effort)) {
        // Codex retains turn overrides in the thread. Reapply the profile when using Automatic.
        const settings = await result("config/read", { cwd });
        model ||= settings?.config?.model;
        effort ||= settings?.config?.model_reasoning_effort;
        if (!model || !effort) {
          const catalog = await modelCatalog();
          model ||= catalog.find(row => row.isDefault)?.model;
          effort ||= catalog.find(row => row.model === model)?.defaultReasoningEffort;
        }
        if (!model) throw new Error("Codex didn’t report a default model. Choose a model ID in Agent Settings.");
      }
      return { model, effort };
    }

    async function start() {
      await result("initialize", { clientInfo: { name: "agent_s", version: "1.0" } });
      write({ method: "initialized" });
      // The Linux guest is already the sandbox and needs access to its own desktop.
      const policy = { cwd: process.cwd(), approvalPolicy: "never" };
      const { model, effort } = await turnSettings(policy.cwd);
      const settings = { ...policy, model, sandbox: "danger-full-access" };
      const opened = resume
        ? await result("thread/resume", { ...settings, threadId: resume, excludeTurns: true })
        : await result("thread/start", settings);
      threadID = opened?.thread?.id;
      if (!threadID || (resume && threadID !== resume)) throw new Error("Codex didn’t open the expected thread.");
      const started = await result("turn/start", {
        ...policy, model, effort, threadId: threadID, sandboxPolicy: { type: "dangerFullAccess" },
        input: [{ type: "text", text: prompt, text_elements: [] }]
      });
      turnID = started?.turn?.id;
      if (!turnID) throw new Error("Codex didn’t start a turn.");
      emit("thread.started", { thread_id: threadID, model: model ?? opened.model });
      for (const [method, params] of earlyEvents) event(method, params);
      if (!completion) emit("agent_s_steer_ready");
    }

    start().catch(fail);
    """#
}
