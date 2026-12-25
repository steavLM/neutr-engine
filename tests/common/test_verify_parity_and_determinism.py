#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Mock HTTP server unit tests for tools/verify_parity_and_determinism.py."""

from __future__ import annotations

import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import typing
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "verify_parity_and_determinism.py"
sys.path.insert(0, str(REPO_ROOT / "tools"))

import verify_parity_and_determinism as gate  # noqa: E402


REALISTIC_OUTPUTS: dict[str, str] = {
    "red_black_tree_python": (
        "class Node:\n"
        "    def __init__(self, key, color='RED', left=None, right=None, parent=None):\n"
        "        self.key = key\n"
        "        self.color = color\n"
        "        self.left = left\n"
        "        self.right = right\n"
        "        self.parent = parent\n\n"
        "class RedBlackTree:\n"
        "    def __init__(self):\n"
        "        self.nil = Node(None, color='BLACK')\n"
        "        self.root = self.nil\n\n"
        "    def left_rotate(self, x):\n"
        "        y = x.right\n"
        "        x.right = y.left\n"
        "        if y.left != self.nil:\n"
        "            y.left.parent = x\n"
        "        y.parent = x.parent\n"
        "        if x.parent is None:\n"
        "            self.root = y\n"
        "        elif x == x.parent.left:\n"
        "            x.parent.left = y\n"
        "        else:\n"
        "            x.parent.right = y\n"
        "        y.left = x\n"
        "        x.parent = y\n\n"
        "    def right_rotate(self, y):\n"
        "        x = y.left\n"
        "        y.left = x.right\n"
        "        if x.right != self.nil:\n"
        "            x.right.parent = y\n"
        "        x.parent = y.parent\n"
        "        if y.parent is None:\n"
        "            self.root = x\n"
        "        elif y == y.parent.right:\n"
        "            y.parent.right = x\n"
        "        else:\n"
        "            y.parent.left = x\n"
        "        x.right = y\n"
        "        y.parent = x\n\n"
        "    def insert(self, key):\n"
        "        z = Node(key, color='RED', left=self.nil, right=self.nil)\n"
        "        y = None\n"
        "        x = self.root\n"
        "        while x != self.nil:\n"
        "            y = x\n"
        "            x = x.left if z.key < x.key else x.right\n"
        "        z.parent = y\n"
        "        if y is None:\n"
        "            self.root = z\n"
        "        elif z.key < y.key:\n"
        "            y.left = z\n"
        "        else:\n"
        "            y.right = z\n"
        "        self._fix_insert(z)\n\n"
        "    def _fix_insert(self, z):\n"
        "        while z.parent and z.parent.color == 'RED':\n"
        "            if z.parent == z.parent.parent.left:\n"
        "                u = z.parent.parent.right\n"
        "                if u.color == 'RED':\n"
        "                    z.parent.color = 'BLACK'\n"
        "                    u.color = 'BLACK'\n"
        "                    z.parent.parent.color = 'RED'\n"
        "                    z = z.parent.parent\n"
        "                else:\n"
        "                    if z == z.parent.right:\n"
        "                        z = z.parent\n"
        "                        self.left_rotate(z)\n"
        "                    z.parent.color = 'BLACK'\n"
        "                    z.parent.parent.color = 'RED'\n"
        "                    self.right_rotate(z.parent.parent)\n"
        "            else:\n"
        "                u = z.parent.parent.left\n"
        "                if u.color == 'RED':\n"
        "                    z.parent.color = 'BLACK'\n"
        "                    u.color = 'BLACK'\n"
        "                    z.parent.parent.color = 'RED'\n"
        "                    z = z.parent.parent\n"
        "                else:\n"
        "                    if z == z.parent.left:\n"
        "                        z = z.parent\n"
        "                        self.right_rotate(z)\n"
        "                    z.parent.color = 'BLACK'\n"
        "                    z.parent.parent.color = 'RED'\n"
        "                    self.left_rotate(z.parent.parent)\n"
        "        self.root.color = 'BLACK'\n\n"
        "    def search(self, key):\n"
        "        cur = self.root\n"
        "        while cur != self.nil:\n"
        "            if key == cur.key:\n"
        "                return True\n"
        "            cur = cur.left if key < cur.key else cur.right\n"
        "        return False\n\n"
        "    def inorder(self):\n"
        "        out = []\n"
        "        def walk(node):\n"
        "            if node != self.nil:\n"
        "                walk(node.left)\n"
        "                out.append(node.key)\n"
        "                walk(node.right)\n"
        "        walk(self.root)\n"
        "        return out\n"
    ),
    "algebra": (
        "Multiply the first equation by 2: 6x + 4y = 38. "
        "Add the second equation (5x - 4y = 17): 11x = 55, so x = 5. "
        "Substitute back: 3(5) + 2y = 19 implies 2y = 4, so y = 2. "
        "Check: 5(5) - 4(2) = 17. Finally, x^2 + xy + y^2 = 25 + 10 + 4 = 39."
    ),
    "probability": (
        "By Bayes' theorem, P(A|R) = P(R|A)P(A) / (P(R|A)P(A) + P(R|B)P(B)). "
        "With P(A)=P(B)=1/2, P(R|A)=3/8, P(R|B)=6/8, we obtain (3/8)/(9/8) = 1/3."
    ),
    "knights_and_knaves": (
        "Suppose A is a knight; then at least two are knaves, so B and C must both be knaves. "
        "Then B falsely claims A and C match (consistent since knight != knave) and C falsely "
        "claims B is a knight (consistent). Wait: check if A is a knave; then at most one is "
        "a knave, so B and C are both knights, which contradicts B saying A and C match. "
        "Thus uniquely A is a knight, B is a knave, and C is a knave."
    ),
    "sql_window_query": (
        "WITH rep_totals AS (\n"
        "    SELECT region, rep, SUM(amount) AS total_amount\n"
        "    FROM sales\n"
        "    GROUP BY region, rep\n"
        "), ranked AS (\n"
        "    SELECT region, rep, total_amount,\n"
        "           ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_amount DESC, rep ASC) AS rn,\n"
        "           SUM(total_amount) OVER (PARTITION BY region ORDER BY total_amount DESC, rep ASC) /\n"
        "           NULLIF(SUM(total_amount) OVER (PARTITION BY region), 0) AS cum_share\n"
        "    FROM rep_totals\n"
        ")\n"
        "SELECT region, rep, total_amount, cum_share FROM ranked WHERE rn <= 2 ORDER BY region, rn;"
    ),
    "json_extraction": (
        '{"order_id":"ORD-4821","customer":"Maya Lin",'
        '"items":[{"sku":"SKU-A10","qty":2,"unit_price":14.5},'
        '{"sku":"SKU-B22","qty":1,"unit_price":39.0}],'
        '"currency":"USD","expedited":true}'
    ),
}


class MockNeutrServer:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.health_seq: list[typing.Any] = [0.0, 0.0]
        self.health_idx = 0
        self.required_token: str | None = None
        self.req_counts: dict[str, int] = {}
        self.last_auth_headers: list[str | None] = []
        self.responder: typing.Callable[[dict[str, typing.Any], int], dict[str, typing.Any]] = self._default_responder

        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: typing.Any) -> None:
                return

            def _check_auth(self) -> bool:
                auth = self.headers.get("Authorization")
                with owner.lock:
                    owner.last_auth_headers.append(auth)
                    expected = owner.required_token
                if expected is not None and auth != f"Bearer {expected}":
                    body = b'{"error":{"message":"unauthorized"}}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return False
                return True

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                if self.path not in ("/health", "/custom/health"):
                    self.send_response(404)
                    self.end_headers()
                    return
                with owner.lock:
                    idx = min(owner.health_idx, len(owner.health_seq) - 1)
                    ex = owner.health_seq[idx]
                    owner.health_idx += 1
                payload: dict[str, typing.Any] = {
                    "status": "ok" if ex == 0.0 else "degraded",
                    "model": "mock-neutr-qwen",
                    "unsafe_excess_total": ex,
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
                assert req_obj.get("temperature") == 0.0, f"expected temp 0.0, got {req_obj.get('temperature')}"
                prompt_key = req_obj["messages"][-1]["content"]
                with owner.lock:
                    call_idx = owner.req_counts.get(prompt_key, 0)
                    owner.req_counts[prompt_key] = call_idx + 1
                    spec = owner.responder(req_obj, call_idx)

                stream = bool(req_obj.get("stream"))
                if spec.get("force_json") or not stream:
                    content = spec.get("content", "")
                    reasoning = spec.get("reasoning_content")
                    msg: dict[str, typing.Any] = {"role": "assistant", "content": content}
                    if reasoning is not None:
                        msg["reasoning_content"] = reasoning
                    choice: dict[str, typing.Any] = {
                        "index": 0,
                        "message": msg,
                        "finish_reason": spec.get("finish_reason", "stop"),
                    }
                    if "token_ids" in spec:
                        choice["token_ids"] = spec["token_ids"]
                    payload = {
                        "id": "cmpl-mock",
                        "object": "chat.completion",
                        "model": req_obj.get("model", "mock-neutr-qwen"),
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": 16,
                            "completion_tokens": spec.get("completion_tokens", 20),
                            "total_tokens": 36,
                        },
                    }
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send_sse(obj: dict[str, typing.Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if "sse_error" in spec:
                    send_sse({"error": {"message": spec["sse_error"], "type": "server_error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                send_sse(
                    {
                        "id": "cmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": req_obj.get("model", "mock-neutr-qwen"),
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
                reasoning = spec.get("reasoning_content")
                if reasoning:
                    send_sse(
                        {
                            "id": "cmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": req_obj.get("model", "mock-neutr-qwen"),
                            "choices": [
                                {"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}
                            ],
                        }
                    )
                content = spec.get("content", "")
                if content:
                    midpoint = max(1, len(content) // 2)
                    parts = [content[:midpoint], content[midpoint:]] if len(content) > 1 else [content]
                    for part in parts:
                        if part:
                            send_sse(
                                {
                                    "id": "cmpl-mock",
                                    "object": "chat.completion.chunk",
                                    "model": req_obj.get("model", "mock-neutr-qwen"),
                                    "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                                }
                            )
                final_choice: dict[str, typing.Any] = {
                    "index": 0,
                    "delta": {},
                    "finish_reason": spec.get("finish_reason", "stop"),
                }
                if "token_ids" in spec:
                    final_choice["token_ids"] = spec["token_ids"]
                send_sse(
                    {
                        "id": "cmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": req_obj.get("model", "mock-neutr-qwen"),
                        "choices": [final_choice],
                    }
                )
                send_sse(
                    {
                        "id": "cmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": req_obj.get("model", "mock-neutr-qwen"),
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 16,
                            "completion_tokens": spec.get("completion_tokens", 20),
                            "total_tokens": 36,
                        },
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _default_responder(self, req_obj: dict[str, typing.Any], call_idx: int) -> dict[str, typing.Any]:
        user_text = req_obj["messages"][-1]["content"]
        for p in gate.BUILTIN_PROMPTS:
            if p["prompt"] == user_text:
                return {"content": REALISTIC_OUTPUTS[p["id"]], "finish_reason": "stop", "completion_tokens": 48}
        return {"content": f"Deterministic reply for: {user_text}", "finish_reason": "stop", "completion_tokens": 16}

    def reset(
        self,
        *,
        health_seq: list[typing.Any] | None = None,
        responder: typing.Callable[[dict[str, typing.Any], int], dict[str, typing.Any]] | None = None,
        required_token: str | None = None,
    ) -> None:
        with self.lock:
            self.health_seq = list(health_seq) if health_seq is not None else [0.0, 0.0]
            self.health_idx = 0
            self.req_counts = {}
            self.last_auth_headers = []
            self.required_token = required_token
            self.responder = responder if responder is not None else self._default_responder

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class VerifyParityAndDeterminismTests(unittest.TestCase):
    mock: MockNeutrServer

    @classmethod
    def setUpClass(cls) -> None:
        cls.mock = MockNeutrServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.mock.close()

    def setUp(self) -> None:
        self.mock.reset()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOL_PATH), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_clean_pass_with_receipt_and_auth_file(self) -> None:
        secret_value = "mock-bearer-value-for-unit-test"
        self.mock.reset(required_token=secret_value)
        with tempfile.TemporaryDirectory() as tmp:
            key_file = pathlib.Path(tmp) / "api.key"
            key_file.write_text(secret_value + "\n", encoding="utf-8")
            out_path = pathlib.Path(tmp) / "receipt.json"
            proc = self._run_cli(
                "--url",
                self.mock.url,
                "--health-url",
                f"{self.mock.url}/custom/health",
                "--model",
                "mock-neutr-qwen",
                "--api-key-file",
                str(key_file),
                "--toggle",
                "STRATA_GQA8_SPLITK=1",
                "--out",
                str(out_path),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue(out_path.is_file())
            receipt_text = out_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_value, receipt_text)
            self.assertNotIn(secret_value, proc.stdout)
            self.assertNotIn(secret_value, proc.stderr)

            receipt = json.loads(receipt_text)
            self.assertTrue(receipt["passed"])
            self.assertEqual(receipt["status"], "pass")
            self.assertEqual(receipt["ex_before"], 0.0)
            self.assertEqual(receipt["ex_after"], 0.0)
            self.assertEqual(receipt["toggles"]["STRATA_GQA8_SPLITK"], "1")
            self.assertEqual(len(receipt["prompts"]), 6)
            for entry in receipt["prompts"]:
                self.assertIn("tok_s", entry)
                self.assertIn("ttft_ms", entry)
                self.assertTrue(entry["match_r1_r2"])
                self.assertEqual(entry["loop_flags"], [])
                self.assertEqual(entry["ex_before"], 0.0)
                self.assertEqual(entry["ex_after"], 0.0)
                self.assertGreater(entry["tok_s"], 0.0)
                self.assertGreaterEqual(entry["ttft_ms"], 0.0)

    def test_catches_luet_loop(self) -> None:
        self.mock.reset(responder=lambda req, idx: {"content": "Answer: #luet" + "luet" * 20, "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "receipt.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(receipt["passed"])
            self.assertTrue(any("repeated_char_ngram" in f for f in receipt["prompts"][0]["loop_flags"]))

    def test_catches_hash_run(self) -> None:
        self.mock.reset(responder=lambda req, idx: {"content": "Corrupted #### #### #### #### output", "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "receipt_spaced.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any("hash_run" in f for f in receipt["prompts"][0]["loop_flags"]))

        self.mock.reset(responder=lambda req, idx: {"content": "Corrupted " + "#" * 16, "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "receipt_solid.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any("hash_run" in f for f in receipt["prompts"][0]["loop_flags"]))

    def test_catches_empty_response_and_finish_reason_error(self) -> None:
        self.mock.reset(responder=lambda req, idx: {"content": "   ", "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "empty.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any("empty_response" in f for f in receipt["prompts"][0]["loop_flags"]))

        self.mock.reset(responder=lambda req, idx: {"content": "partial text", "finish_reason": "error"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "err.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(any("finish_reason_error" in f for f in receipt["prompts"][0]["loop_flags"]))

    def test_catches_abnormal_repetition_ratio(self) -> None:
        repeated_sentence = "the quick brown fox jumps over the lazy dog again "
        self.mock.reset(responder=lambda req, idx: {"content": repeated_sentence * 12, "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "rep.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            flags = receipt["prompts"][0]["loop_flags"]
            self.assertTrue(
                any("high_ngram_repetition_ratio" in f or "repeated_word_ngram" in f for f in flags),
                msg=f"unexpected flags: {flags}",
            )

        # Also test non-consecutive repetition ratio directly without contiguous loop.
        phrases = [f"segment alpha_{i % 6} beta_{i % 6} gamma delta epsilon" for i in range(30)]
        flags, _metrics = gate.detect_loops(" ".join(phrases), "", "stop", None)
        self.assertIn("high_ngram_repetition_ratio", flags)

    def test_catches_r1_r2_text_and_token_id_mismatch(self) -> None:
        self.mock.reset(
            responder=lambda req, idx: {
                "content": "Solution is 39." if idx == 0 else "Solution is 40.",
                "finish_reason": "stop",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "nd.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(receipt["passed"])
            self.assertFalse(receipt["prompts"][0]["match_r1_r2"])
            self.assertEqual(receipt["prompts"][0]["diff_preview"]["field"], "content")

        self.mock.reset(
            responder=lambda req, idx: {
                "content": "Identical text.",
                "token_ids": [1, 2, 3] if idx == 0 else [1, 9, 3],
                "finish_reason": "stop",
                "force_json": True,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "nd_tok.json"
            proc = self._run_cli("--url", self.mock.url, "--no-stream", "--return-token-ids", "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(receipt["prompts"][0]["match_r1_r2"])
            self.assertEqual(receipt["prompts"][0]["diff_preview"]["field"], "token_ids")

    def test_catches_unsafe_excess_before_and_after(self) -> None:
        self.mock.reset(health_seq=[0.125, 0.125])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "ex_before.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(receipt["passed"])
            self.assertEqual(receipt["ex_before"], 0.125)
            self.assertIsNone(receipt["ex_after"])

        self.mock.reset(health_seq=[0.0, 0.5])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "ex_after.json"
            proc = self._run_cli("--url", self.mock.url, "--out", str(out_path))
            self.assertEqual(proc.returncode, 1)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(receipt["passed"])
            self.assertEqual(receipt["ex_before"], 0.0)
            self.assertEqual(receipt["ex_after"], 0.5)
            self.assertEqual(receipt["prompts"][0]["ex_after"], 0.5)

    def test_save_and_compare_baseline_catches_toggle_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = pathlib.Path(tmp) / "baseline.json"
            out_save = pathlib.Path(tmp) / "save_receipt.json"
            out_same = pathlib.Path(tmp) / "same_receipt.json"
            out_diff = pathlib.Path(tmp) / "diff_receipt.json"

            # Save baseline with toggles all 0.
            p_save = self._run_cli(
                "--url",
                self.mock.url,
                "--toggle",
                "STRATA_GQA8_SPLITK=0",
                "--toggle",
                "STRATA_DF2_P6=0",
                "--toggle",
                "STRATA_SHEXP_KS4=0",
                "--toggle",
                "STRATA_HC_DOWN_1PASS=0",
                "--save-baseline",
                str(baseline_path),
                "--out",
                str(out_save),
            )
            self.assertEqual(p_save.returncode, 0, msg=p_save.stderr)
            self.assertTrue(baseline_path.is_file())

            # Compare identical run -> pass.
            self.mock.reset()
            p_same = self._run_cli(
                "--url",
                self.mock.url,
                "--compare-baseline",
                str(baseline_path),
                "--out",
                str(out_same),
            )
            self.assertEqual(p_same.returncode, 0, msg=p_same.stderr)
            r_same = json.loads(out_same.read_text(encoding="utf-8"))
            self.assertTrue(r_same["baseline"]["matched"])
            self.assertEqual(r_same["baseline"]["diff_count"], 0)

            # Flip STRATA_DF2_P6 and alter one prompt output -> fail with diff.
            def shifted_responder(req_obj: dict[str, typing.Any], call_idx: int) -> dict[str, typing.Any]:
                user_text = req_obj["messages"][-1]["content"]
                for p in gate.BUILTIN_PROMPTS:
                    if p["prompt"] == user_text:
                        text = REALISTIC_OUTPUTS[p["id"]]
                        if p["id"] == "algebra":
                            text = text.replace("39", "41")
                        return {"content": text, "finish_reason": "stop", "completion_tokens": 48}
                return {"content": "ok", "finish_reason": "stop", "completion_tokens": 4}

            self.mock.reset(responder=shifted_responder)
            p_diff = self._run_cli(
                "--url",
                self.mock.url,
                "--toggle",
                "STRATA_DF2_P6=1",
                "--compare-baseline",
                str(baseline_path),
                "--out",
                str(out_diff),
            )
            self.assertEqual(p_diff.returncode, 1)
            r_diff = json.loads(out_diff.read_text(encoding="utf-8"))
            self.assertFalse(r_diff["passed"])
            self.assertFalse(r_diff["baseline"]["matched"])
            self.assertEqual(r_diff["baseline"]["diff_count"], 1)
            self.assertEqual(r_diff["toggles"]["STRATA_DF2_P6"], "1")
            self.assertEqual(r_diff["baseline"]["baseline_toggles"]["STRATA_DF2_P6"], "0")
            alg = next(x for x in r_diff["prompts"] if x["id"] == "algebra")
            self.assertFalse(alg["baseline_match"])
            self.assertIsNotNone(alg["baseline_diff_preview"])

    def test_custom_prompts_file_and_self_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prompts_path = pathlib.Path(tmp) / "prompts.json"
            prompts_path.write_text(
                json.dumps([{"id": "p1", "prompt": "Say hello cleanly.", "max_tokens": 64}]),
                encoding="utf-8",
            )
            out_path = pathlib.Path(tmp) / "custom.json"
            proc = self._run_cli("--url", self.mock.url, "--prompts-file", str(prompts_path), "--out", str(out_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual([p["id"] for p in receipt["prompts"]], ["p1"])

        self_test = self._run_cli("--self-test")
        self.assertEqual(self_test.returncode, 0, msg=self_test.stderr + self_test.stdout)
        self.assertIn("SELF-TEST PASS", self_test.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
