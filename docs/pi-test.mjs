import { agentLoop } from "@earendil-works/pi-agent-core";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import assert from "node:assert/strict";
for (const [id, stopReason, input, expected] of [
  ["apply", "toolUse", { region: "global", exposure: 1 }, 1],
  ["length", "length", { region: "global", exposure: 1 }, 0],
  ["invalid", "toolUse", { exposure: 1 }, 0],
  ["advice", "toolUse", { region: "global" }, 0],
]) {
  let executed = 0,
    round = 0;
  const tool = {
    name: "adjust",
    label: "adjust",
    description: "test",
    parameters: {
      type: "object",
      required: ["region"],
      properties: { region: { type: "string" }, exposure: { type: "number" } },
    },
    execute: async () => {
      executed++;
      return { content: [{ type: "text", text: "ok" }], details: {} };
    },
  };
  const events = agentLoop(
    [{ role: "user", content: "edit", timestamp: 0 }],
    { messages: [], tools: id === "advice" ? [] : [tool] },
    {
      model: { id: "mock", api: "openai-responses", provider: "openai" },
      convertToLlm: (m) => m,
      toolExecution: "sequential",
    },
    undefined,
    () => {
      const stream = createAssistantMessageEventStream();
      queueMicrotask(() => {
        const first = round++ === 0;
        const reason = first ? stopReason : "stop";
        const message = {
          api: "openai-responses",
          model: "mock",
          provider: "openai",
          role: "assistant",
          stopReason: reason,
          timestamp: 0,
          usage: {},
          content: first
            ? [{ type: "toolCall", id: "c1", name: "adjust", arguments: input }]
            : [{ type: "text", text: "reviewed" }],
        };
        stream.push({ type: "done", reason, message });
      });
      return stream;
    },
  );
  let outcomes = [];
  for await (const e of events) {
    if (e.type === "tool_execution_end")
      outcomes.push(e.isError ? "error" : "ok");
  }
  console.log(id, executed, outcomes);
  assert.equal(executed, expected);
}
