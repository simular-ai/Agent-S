"""Builder wrap-up reminder, as a Prime Agent extension.

With SHADOW_EVOL_BUILDER_WRAP_UP_SECONDS=N (and a Builder time limit above N),
every model request the Builder makes after N seconds carries one extra user
message: how many minutes remain and that it should finish, test and document
its package now. The message is added per request, so it survives compaction
and never piles up in the session history. The wording is the one the paper's
runs used.
"""

from __future__ import annotations

import json

WRAP_UP_ENV = "SHADOW_EVOL_BUILDER_WRAP_UP_SECONDS"
EXTENSION_FILENAME = "build_wrap_up.ts"


def wrap_up_seconds(timeout: int | None, raw: str | None) -> int | None:
    """The wrap-up time from the setting, or None when it is unset or not
    strictly between 0 and the Builder's time limit."""
    raw = (raw or "").strip()
    if timeout is None or not raw.isdigit():
        return None
    value = int(raw)
    return value if 0 < value < timeout else None


def wrap_up_extension_source(
    budget_seconds: int,
    wrap_up_after_seconds: int,
    started_unix_ms: int,
    *,
    audit_path: str | None = None,
) -> str:
    if not 0 < wrap_up_after_seconds < budget_seconds:
        raise ValueError("the wrap-up must come before the Builder time limit")
    settings = {
        "budgetSeconds": budget_seconds,
        "wrapUpAfterSeconds": wrap_up_after_seconds,
        "startedUnixMs": started_unix_ms,
    }
    note = (
        "Whatever is in shadow_interface/ when time runs out is what gets "
        "evaluated, so leave it working."
    )
    return f'''import {{ appendFileSync }} from "node:fs";
const budget = {json.dumps(settings)};
const auditPath = {json.dumps(audit_path)};
const extraNote = {json.dumps(note)};
const marker = "[Preparation deadline]\\n";
export default function (pi: any) {{
  const deadline = budget.startedUnixMs + budget.budgetSeconds * 1000;
  const wrapUpAt = budget.startedUnixMs + budget.wrapUpAfterSeconds * 1000;
  let requestNumber = 0;
  // This hook sees the actual OpenAI-compatible request payload. It runs again
  // after compaction and retries without depending on agent lifecycle timers.
  pi.on("before_provider_request", (event: any) => {{
    const now = Date.now();
    requestNumber++;
    if (now < wrapUpAt) return;
    const payload = event.payload;
    if (!payload || !Array.isArray(payload.messages)) {{
      throw new Error("The wrap-up reminder requires an OpenAI-compatible messages payload");
    }}
    const remaining = Math.max(0, Math.ceil((deadline - now) / 60000));
    const content = marker +
      `Build wrap-up: about ${{remaining}} minutes remain in your ` +
      `${{budget.budgetSeconds / 60}}-minute build budget. Please wrap up now. ` +
      "Finish and test the best interface you can with the time remaining, " +
      "document how to use it, and return your final response before the deadline." +
      (extraNote ? " " + extraNote : "");
    // Request-local insertion keeps the instruction present after compaction,
    // without accumulating extra messages in persistent conversation history.
    const messages = payload.messages.filter((message: any) =>
      !(message.role === "user" && typeof message.content === "string" &&
        message.content.startsWith(marker)));
    messages.push({{ role: "user", content }});
    if (auditPath) {{
      try {{
        appendFileSync(auditPath, JSON.stringify({{
          type: "build_wrap_up_included", requestNumber,
          includedUnixMs: now, deadlineUnixMs: deadline,
          elapsedSeconds: (now - budget.startedUnixMs) / 1000,
          remainingSeconds: Math.max(0, (deadline - now) / 1000),
        }}) + "\\n");
      }} catch {{
        // Audit failure must not discard the reminder itself.
        console.error("build_wrap_up_audit_write_failed");
      }}
    }}
    return {{ ...payload, messages }};
  }});
}}
'''
