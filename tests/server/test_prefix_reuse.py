"""Prompts already read, end to end through the server: usage says what the prefix cache restored; once a reply ends
the server reads the conversation's next request up to the reply's end on its own; a prefill-only request reads what
it is sent and says what it holds; and a server started again on the same folder picks a conversation up from disk.

  LX_BIN=build/dromos LX_MODEL=/path/to/model pytest -q tests/server/test_prefix_reuse.py
"""

import os
import socket
import subprocess
import time

import pytest
import requests

LX_BIN = os.environ.get("LX_BIN", "build/dromos")
LX_MODEL = os.environ["LX_MODEL"]

SYSTEM = " ".join(f"Rule {i}: look before you change anything, and say in a sentence what you made." for i in range(90))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, folder, *extra):
        self.port = free_port()
        self.proc = subprocess.Popen(
            [LX_BIN, "serve", LX_MODEL, "--port", str(self.port), "--name", "m", "--sequences", "2",
             "--prefix-dir", str(folder), *extra],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.url = f"http://127.0.0.1:{self.port}"
        for _ in range(600):
            try:
                if requests.get(self.url + "/health", timeout=1).ok:
                    return
            except requests.RequestException:
                time.sleep(0.2)
        raise RuntimeError("the server did not start: " + self.proc.stdout.read())

    def prefix(self):
        return requests.get(self.url + "/health", timeout=5).json()["prefix"]

    def chat(self, messages, **extra):
        body = {"model": "m", "messages": messages, "temperature": 0, "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False}, **extra}
        r = requests.post(self.url + "/v1/chat/completions", json=body, timeout=600)
        assert r.status_code == 200, r.text
        return r.json()

    def wait(self, what, until, seconds=60):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if until(self.prefix()):
                return
            time.sleep(0.1)
        raise AssertionError(f"waited {seconds} s for {what}: {self.prefix()}")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=120)


def cached(answer):
    return answer["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


def first_turn():
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Explain in three paragraphs why the sky is blue."}]


def reply_of(answer):
    message = answer["choices"][0]["message"]
    return {"role": "assistant", "content": message.get("content") or ""}


def test_the_next_turn_is_read_ahead_and_a_restart_picks_it_up_from_disk(tmp_path):
    server = Server(tmp_path)
    try:
        messages = first_turn()
        first = server.chat(messages)
        assert first["usage"]["prompt_tokens"] > 1000
        assert cached(first) == 0
        # Once the reply ends, the server reads the conversation through it.
        server.wait("the read-ahead", lambda p: p["prefills"] >= 1)
        messages += [reply_of(first), {"role": "user", "content": "And at sunset? Two paragraphs."}]
        second = server.chat(messages)
        # Everything before the new message is held: the system turn, the first message and the reply.
        assert cached(second) >= first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"] // 2
        assert second["usage"]["prompt_tokens"] - cached(second) < 64
        server.wait("the read-ahead", lambda p: p["prefills"] >= 2)
    finally:
        server.stop()  # what was not written yet goes to disk as it stops

    again = Server(tmp_path)
    try:
        assert again.prefix()["disk_entries"] >= 1
        messages += [reply_of(second), {"role": "user", "content": "Thanks."}]
        third = again.chat(messages)
        assert again.prefix()["disk_hits"] == 1
        assert third["usage"]["prompt_tokens"] - cached(third) < 64
    finally:
        again.stop()


def test_a_prefill_only_request_reads_the_conversation_before_its_empty_message(tmp_path):
    server = Server(tmp_path, "--no-prepare-next")
    try:
        messages = first_turn()
        held = requests.post(server.url + "/v1/chat/completions", timeout=600,
                             json={"model": "m", "prefill_only": True, "chat_template_kwargs": {"enable_thinking": False},
                                   "messages": messages[:1] + [{"role": "user", "content": ""}]}).json()
        assert held["object"] == "prefill"
        assert held["held_tokens"] > 1000
        assert held["read_tokens"] == held["held_tokens"]  # nothing was held before
        answer = server.chat(messages)
        assert cached(answer) == held["held_tokens"]
        # The same read again holds the same and reads nothing.
        twice = requests.post(server.url + "/v1/chat/completions", timeout=600,
                              json={"model": "m", "prefill_only": True, "chat_template_kwargs": {"enable_thinking": False},
                                    "messages": messages[:1] + [{"role": "user", "content": ""}]}).json()
        assert twice["read_tokens"] == 0
        assert twice["cached_tokens"] == held["held_tokens"]
        # Without the read-ahead, the reply is not read until the next request comes.
        assert server.prefix()["prefills"] == 2
    finally:
        server.stop()
