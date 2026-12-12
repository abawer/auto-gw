import queue
import time
import unittest
from unittest import mock

from src.headless.codex.appserver import AppServerError
from src.headless.codex.bridge import (
    CLIENT_TOOLS_INSTRUCTION,
    BridgeError,
    BridgeRegistry,
    CodexBridge,
)

TOOL = {
    "type": "function",
    "function": {
        "name": "run",
        "description": "Run a command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    },
}


def turn_completed(text, phase=None):
    item = {"type": "agentMessage", "text": text}
    if phase:
        item["phase"] = phase
    return turn_completed_items([item])


def turn_completed_items(items):
    return {
        "jsonrpc": "2.0",
        "method": "turn/completed",
        "params": {
            "threadId": "t1",
            "turn": {"id": "u1", "status": "completed", "items": items},
        },
    }


def tool_call(request_id, call_id, tool="run", arguments=None, thread_id="t1"):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "item/tool/call",
        "params": {
            "threadId": thread_id,
            "turnId": "u1",
            "callId": call_id,
            "tool": tool,
            "arguments": {} if arguments is None else arguments,
        },
    }


class FakeApp:
    def __init__(self):
        self.requests = []
        self.responses = []
        self.errors = []
        self.queues = {}
        self.thread_count = 0
        self.turn_count = 0
        self.fail_on = None
        self.alive = True

    def request(self, method, params=None, timeout=None):
        self.requests.append((method, params))
        if method == self.fail_on:
            raise AppServerError("app-server crashed")
        if method == "thread/start":
            self.thread_count += 1
            return {"thread": {"id": f"t{self.thread_count}"}}
        if method == "turn/start":
            self.turn_count += 1
            return {"turn": {"id": f"u{self.turn_count}"}}
        if method == "turn/interrupt":
            return {}
        raise AssertionError(method)

    def notify(self, method, params=None):
        self.requests.append((method, params))

    def respond(self, request_id, result):
        self.responses.append((request_id, result))

    def respond_error(self, request_id, code, message):
        self.errors.append((request_id, code, message))

    def events(self, thread_id):
        return self.queues.setdefault(thread_id, queue.Queue())

    def methods(self):
        return [method for method, _ in self.requests]

    def params_of(self, method):
        return [params for name, params in self.requests if name == method]


def deadline(seconds=2.0):
    return time.monotonic() + seconds


def user(text):
    return {"role": "user", "content": text}


class CodexBridgeTests(unittest.TestCase):
    def make_bridge(self, app=None, max_corrective_retries=3):
        app = app or FakeApp()
        bridge = CodexBridge(
            app, model="gpt-6-luna", max_corrective_retries=max_corrective_retries
        )
        self.addCleanup(bridge.close)
        return bridge, app

    def test_thread_start_uses_dynamic_tools_and_safe_policy(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("hello"))
        decision = bridge.start([user("hi")], [TOOL], "be helpful", deadline())
        self.assertEqual(decision.kind, "final")
        self.assertEqual(decision.text, "hello")
        params = app.params_of("thread/start")[0]
        self.assertEqual(params["sandbox"], "read-only")
        self.assertEqual(params["approvalPolicy"], "never")
        self.assertEqual(params["cwd"], "/tmp")
        self.assertEqual(params["model"], "gpt-6-luna")
        self.assertEqual(
            params["developerInstructions"],
            f"be helpful\n\n{CLIENT_TOOLS_INSTRUCTION}",
        )
        tool = params["dynamicTools"][0]
        self.assertEqual(tool["type"], "function")
        self.assertEqual(tool["name"], "run")
        self.assertEqual(tool["inputSchema"], TOOL["function"]["parameters"])
        turn = app.params_of("turn/start")[0]
        self.assertIn("USER:\nhi", turn["input"][0]["text"])

    def test_client_tools_instruction_without_client_instructions(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("hello"))
        bridge.start([user("hi")], [TOOL], None, deadline())
        params = app.params_of("thread/start")[0]
        self.assertEqual(params["developerInstructions"], CLIENT_TOOLS_INSTRUCTION)

    def test_no_client_tools_instruction_without_dynamic_tools(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("hello"))
        bridge.start([user("hi")], [], "be helpful", deadline())
        params = app.params_of("thread/start")[0]
        self.assertEqual(params["developerInstructions"], "be helpful")

    def test_builtin_tool_use_triggers_corrective_retry(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(
            turn_completed_items(
                [
                    {"type": "fileChange", "status": "failed"},
                    {
                        "type": "agentMessage",
                        "text": "The workspace is read-only, so I can't save it.",
                        "phase": "final_answer",
                    },
                ]
            )
        )
        app.events("t1").put(turn_completed("saved via the client tool"))
        decision = bridge.start([user("save it")], [TOOL], None, deadline())
        self.assertEqual(decision.text, "saved via the client tool")
        self.assertEqual(app.turn_count, 2)
        corrective = app.params_of("turn/start")[1]["input"][0]["text"]
        self.assertIn("dynamic tool(s): run", corrective)

    def test_refusal_text_retries_up_to_the_configured_limit(self):
        bridge, app = self.make_bridge()
        refusal = "I can't save the file because the filesystem is read-only."
        for _ in range(5):
            app.events("t1").put(turn_completed(refusal))
        decision = bridge.start([user("save it")], [TOOL], None, deadline())
        self.assertEqual(decision.text, refusal)
        self.assertEqual(app.turn_count, 4)  # initial turn + 3 corrective retries

    def test_zero_corrective_retry_limit_disables_correction(self):
        bridge, app = self.make_bridge(max_corrective_retries=0)
        refusal = "I can't save the file because the filesystem is read-only."
        app.events("t1").put(turn_completed(refusal))
        decision = bridge.start([user("save it")], [TOOL], None, deadline())
        self.assertEqual(decision.text, refusal)
        self.assertEqual(app.turn_count, 1)

    def test_clean_final_answer_needs_no_correction(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("the host is nuc"))
        decision = bridge.start([user("what host?")], [TOOL], None, deadline())
        self.assertEqual(decision.text, "the host is nuc")
        self.assertEqual(app.turn_count, 1)

    def test_no_dynamic_tools_no_correction(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("the filesystem is read-only"))
        decision = bridge.start([user("save")], [], None, deadline())
        self.assertEqual(decision.text, "the filesystem is read-only")
        self.assertEqual(app.turn_count, 1)

    def test_single_tool_call_returns_openai_tool_calls(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(tool_call(7, "c1", arguments={"cmd": "hostname"}))
        decision = bridge.start([user("run hostname")], [TOOL], None, deadline())
        self.assertEqual(decision.kind, "tool_calls")
        self.assertEqual(len(decision.tool_calls), 1)
        call = decision.tool_calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "run")
        self.assertEqual(call["function"]["arguments"], '{"cmd":"hostname"}')
        self.assertIn(call["id"], bridge.pending)
        self.assertEqual(bridge.pending[call["id"]]["request_id"], 7)

    def test_parallel_tool_calls_are_batched(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(tool_call(7, "c1", tool="run"))
        app.events("t1").put(tool_call(8, "c2", tool="run"))
        decision = bridge.start([user("run both")], [TOOL], None, deadline())
        self.assertEqual(decision.kind, "tool_calls")
        self.assertEqual(len(decision.tool_calls), 2)
        self.assertEqual(len(bridge.pending), 2)

    def test_tool_results_resume_same_turn_to_final_answer(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(tool_call(7, "c1"))
        first = bridge.start([user("go")], [TOOL], None, deadline())
        call_id = first.tool_calls[0]["id"]
        messages = [
            user("go"),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": list(first.tool_calls),
            },
            {"role": "tool", "tool_call_id": call_id, "content": "nuc"},
        ]
        app.events("t1").put(turn_completed("host is nuc"))
        decision = bridge.continue_with(messages, [(call_id, "nuc")], deadline())
        self.assertEqual(decision.kind, "final")
        self.assertEqual(decision.text, "host is nuc")
        self.assertEqual(len(app.responses), 1)
        request_id, result = app.responses[0]
        self.assertEqual(request_id, 7)
        self.assertEqual(result["contentItems"], [{"type": "inputText", "text": "nuc"}])
        self.assertFalse(bridge.pending)

    def test_new_user_turn_reuses_thread(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("one"))
        bridge.start([user("first")], [TOOL], None, deadline())
        app.events("t1").put(turn_completed("two"))
        messages = [
            user("first"),
            {"role": "assistant", "content": "one"},
            user("second"),
        ]
        decision = bridge.start(messages, [TOOL], None, deadline())
        self.assertEqual(decision.text, "two")
        self.assertEqual(app.thread_count, 1)
        self.assertEqual(app.turn_count, 2)
        self.assertIn(
            "USER:\nsecond", app.params_of("turn/start")[1]["input"][0]["text"]
        )
        self.assertNotIn(
            "USER:\nfirst", app.params_of("turn/start")[1]["input"][0]["text"]
        )

    def test_new_user_message_while_parked_resets_thread(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(tool_call(7, "c1"))
        bridge.start([user("go")], [TOOL], None, deadline())
        app.events("t2").put(turn_completed("fresh"))
        decision = bridge.start(
            [user("go"), user("never mind")], [TOOL], None, deadline()
        )
        self.assertEqual(decision.text, "fresh")
        self.assertEqual(app.thread_count, 2)
        self.assertEqual(app.errors[0][0], 7)
        self.assertFalse(bridge.pending)

    def test_history_divergence_resets_thread(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("one"))
        bridge.start([user("first")], [TOOL], None, deadline())
        app.events("t2").put(turn_completed("two"))
        messages = [user("edited first"), {"role": "assistant", "content": "one"}]
        decision = bridge.start(messages + [user("next")], [TOOL], None, deadline())
        self.assertEqual(decision.text, "two")
        self.assertEqual(app.thread_count, 2)
        self.assertIn(
            "USER:\nedited first", app.params_of("turn/start")[1]["input"][0]["text"]
        )

    def test_identical_retried_request_replays_decision(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("answer"))
        messages = [user("hello")]
        first = bridge.start(messages, [TOOL], None, deadline())
        second = bridge.start(messages, [TOOL], None, deadline())
        self.assertIs(first, second)
        self.assertEqual(app.thread_count, 1)
        self.assertEqual(app.turn_count, 1)

    def test_turn_timeout_interrupts_and_fails(self):
        bridge, app = self.make_bridge()
        with self.assertRaises(BridgeError):
            bridge.start([user("hang")], [TOOL], None, deadline(0.05))
        self.assertIn("turn/interrupt", app.methods())

    def test_transport_failure_becomes_bridge_error(self):
        app = FakeApp()
        app.fail_on = "thread/start"
        bridge, _ = self.make_bridge(app)
        with self.assertRaises(BridgeError):
            bridge.start([user("hi")], [TOOL], None, deadline())

    def test_tool_results_without_parked_calls_fail_closed(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(turn_completed("unused"))
        bridge.start([user("hi")], [TOOL], None, deadline())
        messages = [
            user("hi"),
            {"role": "assistant", "content": None, "tool_calls": []},
            {"role": "tool", "tool_call_id": "call_x", "content": "x"},
        ]
        with self.assertRaises(BridgeError):
            bridge.continue_with(messages, [("call_x", "x")], deadline())

    def test_parked_call_expiry_resets_session(self):
        bridge, app = self.make_bridge()
        app.events("t1").put(tool_call(7, "c1"))
        bridge.start([user("go")], [TOOL], None, deadline())
        for parked in bridge.pending.values():
            parked["created"] -= 10_000
        self.assertFalse(bridge.reap(time.monotonic()))
        self.assertFalse(bridge.pending)
        self.assertIsNone(bridge.thread_id)
        self.assertEqual(app.errors[0][0], 7)

    def test_old_tool_results_do_not_trigger_continuation(self):
        registry = BridgeRegistry()
        bridge = mock.Mock()
        bridge.pending = {}
        messages = [
            user("first"),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_old",
                        "type": "function",
                        "function": {"name": "run", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_old", "content": "old"},
            {"role": "assistant", "content": "done"},
            user("second"),
        ]
        registry._run_turn(bridge, {"messages": messages}, deadline())
        bridge.continue_with.assert_not_called()
        bridge.start.assert_called_once()

    def test_current_tool_results_continue_the_turn(self):
        registry = BridgeRegistry()
        bridge = mock.Mock()
        bridge.pending = {"call_1": {}}
        messages = [
            user("first"),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "out"},
        ]
        registry._run_turn(bridge, {"messages": messages}, deadline())
        bridge.continue_with.assert_called_once()
        bridge.start.assert_not_called()

    def test_final_answer_prefers_final_answer_phase(self):
        bridge, app = self.make_bridge()
        event = turn_completed("partial", phase="commentary")
        event["params"]["turn"]["items"].append(
            {"type": "agentMessage", "text": "real", "phase": "final_answer"}
        )
        app.events("t1").put(event)
        decision = bridge.start([user("hi")], [], None, deadline())
        self.assertEqual(decision.text, "real")


if __name__ == "__main__":
    unittest.main()
