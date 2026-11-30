"""Reasoning the model never closes: a thinking reply that samples its end of turn inside its reasoning goes on to an
answer, because the engine takes that token as the reasoning's end (engine/runtime/think_close.h). Metis-1.7 Logos
Research Preview does this when asked an open question about an image, so the test needs that model's folder.

  LX_BIN=build/dromos LX_MODEL=/path/to/Metis-1.7-Logos-Research-Preview-NVFP4 pytest -q tests/server/test_reasoning_close.py

LX_IMAGE names an image file to ask about (a photo makes the habit surest); without it the test draws its own. The
test finds a question the model ends inside its reasoning with the rule off ("close_reasoning": false), and skips when
this model closes its own reasoning on every one of them.
"""

import base64
import json
import os
import socket
import struct
import subprocess
import time
import zlib

import pytest
import requests

LX_BIN = os.environ.get("LX_BIN", "build/dromos")
LX_MODEL = os.environ["LX_MODEL"]
NAME = "logos"
END_OF_TURN = ("<|end|>", "<|endoftext|>")
QUESTIONS = ["What is this?", "What is in this picture?", "Describe this image.", "What am I looking at here?"]


def drawn_png(size=384):
    """A red disc and a blue square on pale grey, as PNG bytes: enough of a picture to ask about."""
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            if (x - size * 0.32) ** 2 + (y - size * 0.4) ** 2 < (size * 0.2) ** 2:
                rows += bytes((214, 40, 40))
            elif size * 0.58 < x < size * 0.88 and size * 0.5 < y < size * 0.8:
                rows += bytes((38, 84, 196))
            else:
                rows += bytes((236, 236, 232))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))


def image_url():
    path = os.environ.get("LX_IMAGE")
    if not path:
        return "data:image/png;base64," + base64.b64encode(drawn_png()).decode()
    kind = {"jpg": "jpeg", "jpeg": "jpeg", "webp": "webp"}.get(path.rsplit(".", 1)[-1].lower(), "png")
    with open(path, "rb") as f:
        return "data:image/%s;base64,%s" % (kind, base64.b64encode(f.read()).decode())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base():
    port = free_port()
    proc = subprocess.Popen([LX_BIN, "serve", LX_MODEL, "--port", str(port), "--name", NAME],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(900):
            if proc.poll() is not None:
                raise RuntimeError("the server did not start: " + proc.stdout.read())
            try:
                if requests.get(url + "/health", timeout=1).ok:
                    break
            except requests.RequestException:
                time.sleep(0.2)
        else:
            raise RuntimeError("the server did not start in time")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def body_for(question, image=True, **extra):
    content = [{"type": "text", "text": question}]
    if image:
        content.insert(0, {"type": "image_url", "image_url": {"url": image_url()}})
    return {"model": NAME, "temperature": 0, "max_tokens": 1024, "messages": [{"role": "user", "content": content}],
            **extra}


def ask(base, question, image=True, **extra):
    r = requests.post(base + "/v1/chat/completions", json=body_for(question, image, **extra), timeout=600)
    assert r.status_code == 200, r.text
    return r.json()


def ended_inside_reasoning(reply):
    choice = reply["choices"][0]
    message = choice["message"]
    return choice["finish_reason"] == "stop" and not message["content"] and bool(message.get("reasoning_content"))


@pytest.fixture(scope="module")
def unclosed(base):
    """A question the model ends inside its reasoning, with what it wrote when left alone."""
    for question in QUESTIONS:
        alone = ask(base, question, close_reasoning=False)
        if ended_inside_reasoning(alone):
            return question, alone
    pytest.skip("this model closed its own reasoning on every question")


def closed_count(base):
    return requests.get(base + "/health", timeout=5).json()["reasoning"]["closed_by_engine"]


def test_left_alone_the_reply_is_all_reasoning(unclosed):
    _, alone = unclosed
    assert "reasoning_closed_by_engine" not in alone["choices"][0]


def test_the_reply_goes_on_to_an_answer(base, unclosed):
    question, alone = unclosed
    before = closed_count(base)
    reply = ask(base, question)
    choice = reply["choices"][0]
    assert choice["reasoning_closed_by_engine"] is True
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"].strip()
    # Greedy, one request at a time: the reasoning is the one the model wrote when left alone, and the answer is new.
    assert choice["message"]["reasoning_content"] == alone["choices"][0]["message"]["reasoning_content"]
    assert reply["usage"]["completion_tokens"] > alone["usage"]["completion_tokens"]
    assert closed_count(base) == before + 1


def test_a_stream_says_so_on_its_last_chunk(base, unclosed):
    question, _ = unclosed
    chunks = []
    with requests.post(base + "/v1/chat/completions", json=body_for(question, stream=True), stream=True, timeout=600) as r:
        assert r.status_code == 200, r.text
        for line in r.iter_lines(decode_unicode=True):
            if line and line.startswith("data:") and line[5:].strip() != "[DONE]":
                chunks.append(json.loads(line[5:]))
    choices = [c["choices"][0] for c in chunks if c.get("choices")]
    assert "".join(c["delta"].get("content") or "" for c in choices).strip()
    flagged = [c for c in choices if "reasoning_closed_by_engine" in c]
    assert len(flagged) == 1
    assert flagged[0]["reasoning_closed_by_engine"] is True and flagged[0]["finish_reason"] == "stop"
    assert flagged[0] is choices[-1]


def test_the_written_token_reports_the_end_of_turn_it_stands_for(base, unclosed):
    question, _ = unclosed
    reply = ask(base, question, logprobs=True, top_logprobs=3)
    choice = reply["choices"][0]
    assert choice["reasoning_closed_by_engine"] is True
    ends = [t for t in choice["logprobs"]["content"] if t["token"] == "<|think_end|>"]
    assert len(ends) == 1
    top = ends[0]["top_logprobs"][0]
    assert top["token"] in END_OF_TURN
    assert ends[0]["logprob"] == top["logprob"]
    # The turn's own end is sampled, never written: it is not among the reply's tokens.
    assert not [t for t in choice["logprobs"]["content"] if t["token"] in END_OF_TURN]


def test_a_reply_under_a_grammar_never_needs_it(base, unclosed):
    question, _ = unclosed
    reply = ask(base, question + " Answer as JSON with one key, \"answer\".", response_format={"type": "json_object"})
    choice = reply["choices"][0]
    assert "reasoning_closed_by_engine" not in choice
    assert isinstance(json.loads(choice["message"]["content"]), dict)


def test_a_direct_reply_has_no_reasoning_to_close(base, unclosed):
    question, _ = unclosed
    reply = ask(base, question, chat_template_kwargs={"enable_thinking": False})
    choice = reply["choices"][0]
    assert "reasoning_closed_by_engine" not in choice
    assert choice["message"]["content"].strip()


def test_a_reply_that_closes_its_own_reasoning_is_the_same_either_way(base):
    question = "What is 17 times 6? Reply with the number."
    alone = ask(base, question, image=False, close_reasoning=False)
    if ended_inside_reasoning(alone):
        pytest.skip("the model ended inside its reasoning on a text question too")
    reply = ask(base, question, image=False)
    assert "reasoning_closed_by_engine" not in reply["choices"][0]
    assert reply["choices"][0]["message"] == alone["choices"][0]["message"]
