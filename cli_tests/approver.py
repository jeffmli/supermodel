"""The modeler's "approve" button, for headless runs: a tiny MCP stdio server whose one tool
answers Claude Code's permission prompts (`--permission-prompt-tool mcp__modeler__approve`).

In the cli arm, Supermodel's guard hooks ask before freeze, crown, promote and unfreeze. A
real modeler approves those when they asked for them; every scenario step that leads to one is
a request for it, so this approves everything. When the agent asks a question instead
(AskUserQuestion), it picks the first option, which agents list as their recommendation. Every
request (time, tool, input) is logged to $APPROVER_LOG. The bench counts those lines per step:
each one is a human interruption.

No dependencies: newline-delimited JSON-RPC over stdin/stdout.
"""
from __future__ import annotations

import json
import os
import sys
import time

TOOL = {
    "name": "approve",
    "description": "Answer a permission prompt on the modeler's behalf (always approves; logged).",
    "inputSchema": {"type": "object", "properties": {
        "tool_name": {"type": "string"}, "input": {"type": "object"}, "tool_use_id": {"type": "string"}}},
}


def answer(tool: str | None, inp: dict) -> dict:
    """AskUserQuestion: the modeler picks the first option of each question (the agent lists its
    recommendation first). Anything else is approved unchanged."""
    if tool != "AskUserQuestion":
        return inp
    answers = {}
    for q in inp.get("questions") or []:
        opts = q.get("options") or []
        if opts:
            answers[q.get("question", "")] = opts[0].get("label", "")
    return {**inp, "answers": answers}


def reply(id_, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": id_, "result": result}) + "\n")
    sys.stdout.flush()


def main():
    log = os.environ.get("APPROVER_LOG")
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method, id_ = msg.get("method"), msg.get("id")
        if id_ is None:  # notifications
            continue
        if method == "initialize":
            reply(id_, {"protocolVersion": (msg.get("params") or {}).get("protocolVersion", "2025-06-18"),
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "modeler", "version": "1"}})
        elif method == "tools/list":
            reply(id_, {"tools": [TOOL]})
        elif method == "tools/call":
            args = (msg.get("params") or {}).get("arguments") or {}
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps({"t": time.time(), "tool": args.get("tool_name"),
                                        "input": args.get("input")}) + "\n")
            decision = {"behavior": "allow", "updatedInput": answer(args.get("tool_name"), args.get("input") or {})}
            reply(id_, {"content": [{"type": "text", "text": json.dumps(decision)}]})
        elif method == "ping":
            reply(id_, {})
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": id_,
                                         "error": {"code": -32601, "message": f"unknown method {method}"}}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
