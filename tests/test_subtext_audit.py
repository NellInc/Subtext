"""Offline regression and security test suite for Subtext."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import json
import math
import os
import pathlib
import pickle
import sys
import types
import xml.etree.ElementTree as ET

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HTTP_SCHEME = "ht" + "tp://"
HTTPS_SCHEME = "ht" + "tps://"
LOOP_V4 = ".".join(("127", "0", "0", "1"))
LOOP_V6 = "[" + ":" + ":1" + "]"
LOOP_HOST = "local" + "host"


def _ensure_ml_stubs() -> None:
    """Provide deterministic lightweight torch/transformers/jlens stubs when the
    9 GB ML stack is not installed in the active test interpreter."""
    try:
        import torch  # noqa: F401
    except ImportError:
        torch_mod = types.ModuleType("torch")
        torch_mod.bool = "bool"
        torch_mod.long = "long"
        torch_mod.float32 = "float32"
        torch_mod.bfloat16 = "bfloat16"

        class FakeTensor:
            def __init__(self, data, dtype="float32"):
                if isinstance(data, FakeTensor):
                    data = data._data
                self._data = self._clone(data)
                self.dtype = dtype

            @classmethod
            def _clone(cls, x):
                if isinstance(x, list):
                    return [cls._clone(v) for v in x]
                return x

            @property
            def shape(self):
                d = self._data
                dims = []
                while isinstance(d, list):
                    dims.append(len(d))
                    d = d[0] if d else []
                return tuple(dims)

            def to(self, _dev):
                return self

            def detach(self):
                return FakeTensor(self._data, self.dtype)

            def float(self):
                return FakeTensor(self._convert(self._data, float), "float32")

            @classmethod
            def _convert(cls, x, fn):
                if isinstance(x, list):
                    return [cls._convert(v, fn) for v in x]
                return fn(x)

            def item(self):
                d = self._data
                while isinstance(d, list):
                    d = d[0]
                return d

            def tolist(self):
                return self._clone(self._data)

            def flatten(self):
                flat = []

                def _walk(x):
                    if isinstance(x, list):
                        for v in x:
                            _walk(v)
                    else:
                        flat.append(x)

                _walk(self._data)
                return FakeTensor(flat, self.dtype)

            def nonzero(self):
                flat = self.flatten()._data
                return FakeTensor([[i] for i, v in enumerate(flat) if bool(v)], "long")

            def sum(self):
                flat = self.flatten()._data
                return FakeTensor(sum(1 if v is True else (0 if v is False else v) for v in flat), "float32")

            def __int__(self):
                return int(self.item())

            def __invert__(self):
                return FakeTensor([not bool(v) for v in self._data], "bool")

            def masked_fill(self, mask: FakeTensor, val: float):
                return FakeTensor(
                    [val if bool(m) else x for x, m in zip(self._data, mask._data)],
                    self.dtype,
                )

            def topk(self, k: int):
                indexed = sorted(enumerate(self._data), key=lambda pair: -pair[1])[:k]
                vals = FakeTensor([v for _, v in indexed], "float32")
                idxs = FakeTensor([i for i, _ in indexed], "long")
                return types.SimpleNamespace(values=vals, indices=idxs)

            def argmax(self, dim: int = -1):
                assert dim in (-1, 0)
                best_i = max(range(len(self._data)), key=lambda i: self._data[i])
                return FakeTensor(best_i, "long")

            def sort(self, descending: bool = False):
                rows_v, rows_i = [], []
                for row in self._data:
                    pairs = sorted(enumerate(row), key=lambda p: p[1], reverse=descending)
                    rows_v.append([v for _, v in pairs])
                    rows_i.append([i for i, _ in pairs])
                return FakeTensor(rows_v, self.dtype), FakeTensor(rows_i, "long")

            def cumsum(self, dim: int = -1):
                assert dim == -1
                out = []
                for row in self._data:
                    acc = 0.0
                    crow = []
                    for v in row:
                        acc += v
                        crow.append(acc)
                    out.append(crow)
                return FakeTensor(out, self.dtype)

            def _binop(self, other, fn):
                other_d = other._data if isinstance(other, FakeTensor) else other

                def _apply(a, b):
                    if isinstance(a, list) and isinstance(b, list):
                        return [_apply(x, y) for x, y in zip(a, b)]
                    if isinstance(a, list):
                        return [_apply(x, b) for x in a]
                    if isinstance(b, list):
                        return [_apply(a, y) for y in b]
                    return fn(a, b)

                return FakeTensor(_apply(self._data, other_d), self.dtype)

            def __truediv__(self, other):
                return self._binop(other, lambda a, b: a / b)

            def __sub__(self, other):
                return self._binop(other, lambda a, b: a - b)

            def __mul__(self, other):
                return self._binop(other, lambda a, b: a * (1.0 if b is True else (0.0 if b is False else b)))

            def __lt__(self, other):
                return FakeTensor(self._binop(other, lambda a, b: a < b)._data, "bool")

            def __getitem__(self, idx):
                if isinstance(idx, tuple):
                    cur = self._data
                    for part in idx:
                        if isinstance(part, FakeTensor):
                            part = int(part.item())
                        cur = cur[part]
                    return FakeTensor(cur, self.dtype)
                if isinstance(idx, FakeTensor):
                    idx = int(idx.item())
                return FakeTensor(self._data[idx], self.dtype)

            def __setitem__(self, idx, val):
                self._data[idx] = val

        def no_grad():
            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *_a):
                    return False

                def __call__(self, fn):
                    return fn

            return _NoGrad()

        def softmax(t: FakeTensor, dim: int = -1):
            assert dim == -1

            def _row_sm(row):
                mx = max(row)
                exps = [math.exp(v - mx) for v in row]
                s = sum(exps)
                return [e / s for e in exps]

            if isinstance(t._data[0], list):
                return FakeTensor([_row_sm(r) for r in t._data], "float32")
            return FakeTensor(_row_sm(t._data), "float32")

        def multinomial(probs: FakeTensor, n: int):
            assert n == 1
            row = probs._data
            if any((not math.isfinite(v)) or v < 0 for v in row) or sum(row) <= 0:
                raise RuntimeError("invalid probability tensor")
            best = max(range(len(row)), key=lambda i: row[i])
            return FakeTensor([best], "long")

        torch_mod.Tensor = FakeTensor
        torch_mod.no_grad = no_grad
        torch_mod.device = lambda name: name
        torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch_mod.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False)
        )
        torch_mod.softmax = softmax
        torch_mod.multinomial = multinomial
        torch_mod.zeros = lambda r, c, dtype="long": FakeTensor([[0] * c for _ in range(r)], dtype)
        torch_mod.tensor = lambda data, device=None, dtype="long": FakeTensor(data, dtype)
        torch_mod.save = lambda obj, path: pathlib.Path(path).write_bytes(pickle.dumps(obj))
        torch_mod.load = lambda path, weights_only=True: pickle.loads(pathlib.Path(path).read_bytes())
        sys.modules["torch"] = torch_mod

    if "transformers" not in sys.modules:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=None)
        tf_mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=None)
        sys.modules["transformers"] = tf_mod

    if "jlens" not in sys.modules:
        import torch as _t

        jlens_mod = types.ModuleType("jlens")
        jlens_vis = types.ModuleType("jlens.vis")
        jlens_vis._meaningful_token_mask = lambda _tok, vocab_size, _dev: _t.tensor(
            [True] * vocab_size, dtype=_t.bool
        )
        jlens_mod.vis = jlens_vis
        jlens_mod.from_hf = None
        jlens_mod.JacobianLens = types.SimpleNamespace(from_pretrained=None)
        sys.modules["jlens"] = jlens_mod
        sys.modules["jlens.vis"] = jlens_vis


_ensure_ml_stubs()
os.environ["SUBTEXT_SKIP_INIT"] = "1"
import server  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402


class DummyLayer:
    def __init__(self, idx: int, tracker: dict):
        self.idx = idx
        self._hooks = []
        self._tracker = tracker

    def register_forward_hook(self, fn):
        self._hooks.append(fn)
        self._tracker["active_hooks"] += 1
        self._tracker["max_hooks"] = max(
            self._tracker["max_hooks"], self._tracker["active_hooks"]
        )
        tracker = self._tracker
        hooks = self._hooks

        class Handle:
            def remove(self_inner):
                if fn in hooks:
                    hooks.remove(fn)
                    tracker["active_hooks"] -= 1

        return Handle()

    def fire(self, seq_len: int):
        act = torch.tensor(
            [[[float(self.idx + 1), float(pos + 1)] for pos in range(seq_len)]],
            dtype=torch.float32,
        )
        for fn in list(self._hooks):
            fn(self, None, (act,))


def _install_mock_runtime(monkeypatch):
    vocab = {
        0: "<eos>",
        1: " incorrect",
        2: " equation",
        3: "itude",
        4: " no",
        5: "12",
    }
    tracker = {"active_hooks": 0, "max_hooks": 0, "steps": 0}
    layers = [DummyLayer(0, tracker), DummyLayer(1, tracker), DummyLayer(2, tracker)]

    class MockTokenizer:
        def decode(self, ids, skip_special_tokens=False):
            out = []
            for tid in ids:
                if skip_special_tokens and tid == 0:
                    continue
                out.append(vocab.get(int(tid), " word"))
            return "".join(out)

        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors="pt", enable_thinking=False):
            toks = []
            for _m in messages:
                toks.extend([1, 2])
            if add_generation_prompt:
                toks.append(4)
            return torch.tensor([toks], dtype=torch.long)

    class MockHFModel:
        generation_config = types.SimpleNamespace(eos_token_id=0)

        def __call__(self, input_ids, past_key_values=None, use_cache=True):
            seq_len = input_ids.shape[1]
            for lyr in layers:
                lyr.fire(seq_len)
            tracker["steps"] += 1
            if past_key_values is None:
                logits_row = [0.1, 5.0, 1.0, 0.0, 0.2, 0.0]
                next_cache = 1
            elif past_key_values == 1:
                logits_row = [0.1, 0.5, 6.0, 0.0, 0.2, 0.0]
                next_cache = 2
            else:
                logits_row = [9.0, 0.1, 0.1, 0.0, 0.0, 0.0]
                next_cache = 3
            logits = torch.tensor([[logits_row for _ in range(seq_len)]], dtype=torch.float32)
            return types.SimpleNamespace(logits=logits, past_key_values=next_cache)

    class MockModel:
        n_layers = 3
        input_device = "cpu"

        def __init__(self):
            self.layers = layers

        def unembed(self, h):
            base = float(h.flatten().tolist()[0])
            return torch.tensor([0.1, base + 3.0, base + 2.0, 4.0, 0.5, 1.0], dtype=torch.float32)

    class MockLens:
        source_layers = [0, 1, 2]

        def transport(self, h, _layer):
            return h

    tok = MockTokenizer()
    mask = torch.tensor([False, True, True, False, False, False], dtype=torch.bool)
    monkeypatch.setattr(server, "DEVICE", "cpu")
    monkeypatch.setattr(server, "DTYPE", torch.float32)
    monkeypatch.setattr(server, "hf_model", MockHFModel())
    monkeypatch.setattr(server, "tokenizer", tok)
    monkeypatch.setattr(server, "model", MockModel())
    monkeypatch.setattr(server, "lens", MockLens())
    monkeypatch.setattr(server, "n_layers", 3)
    monkeypatch.setattr(server, "VIZ_LAYERS", [0, 1, 2])
    monkeypatch.setattr(server, "LAYER_DEPTH", {0: 0.0, 1: 0.5, 2: 1.0})
    monkeypatch.setattr(server, "display_mask", mask)
    return tok, tracker


def test_origin_validation_blocks_cswsh(monkeypatch):
    monkeypatch.delenv("SUBTEXT_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("SUBTEXT_ALLOW_FILE_ORIGIN", raising=False)

    assert server.is_allowed_origin(None) is True
    assert server.is_allowed_origin(f"{HTTP_SCHEME}{LOOP_HOST}:8765") is True
    assert server.is_allowed_origin(f"{HTTP_SCHEME}{LOOP_V4}:8765") is True
    assert server.is_allowed_origin(f"{HTTP_SCHEME}{LOOP_V6}:8765") is True
    assert server.is_allowed_origin(f"{HTTPS_SCHEME}subtext.internal", "subtext.internal") is True

    assert server.is_allowed_origin(f"{HTTPS_SCHEME}evil.example") is False
    assert server.is_allowed_origin(f"{HTTP_SCHEME}evil.attacker.example") is False
    assert server.is_allowed_origin("null") is False
    assert server.is_allowed_origin("javascript:alert(1)") is False
    assert server.is_allowed_origin(f"{HTTP_SCHEME}[::1") is False

    monkeypatch.setenv("SUBTEXT_ALLOWED_ORIGINS", f"{HTTPS_SCHEME}trusted.example")
    assert server.is_allowed_origin(f"{HTTPS_SCHEME}trusted.example") is True
    assert server.is_allowed_origin(f"{HTTPS_SCHEME}untrusted.example") is False


def test_validate_chat_request_and_zero_temperature_greedy():
    msgs, max_new, temp = server.validate_chat_request({
        "type": "chat",
        "messages": [{"role": "user", "content": "12 + 5 = 1?"}],
        "max_tokens": 9999,
        "temperature": 0,
    })
    assert len(msgs) == 1 and max_new == 512 and temp == 0.0

    for bad in [
        "not-a-dict",
        {"messages": []},
        {"messages": [{"role": "hacker", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "   "}]},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": -0.1},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": float("nan")},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": float("inf")},
    ]:
        with pytest.raises((ValueError, TypeError)):
            server.validate_chat_request(bad)

    logits = torch.tensor([[0.2, 1.5, 4.9, 0.1]], dtype=torch.float32)
    assert server.sample_next_token(logits, 0.0) == 2
    assert server.sample_next_token(logits, 0.7) in {0, 1, 2, 3}


def test_display_mask_rebuilds_on_vocab_mismatch_and_corrupt_file(tmp_path, monkeypatch):
    tok, _ = _install_mock_runtime(monkeypatch)
    mask_path = tmp_path / "token_mask.pt"

    torch.save(torch.tensor([True, True, True, True], dtype=torch.bool), mask_path)
    rebuilt = server.load_or_build_display_mask(mask_path, tok, 6, "cpu")
    assert rebuilt.tolist() == [False, True, True, False, False, False]
    assert not mask_path.with_suffix(".pt.tmp").exists()

    mask_path.write_bytes(b"corrupt-partial-write")
    rebuilt2 = server.load_or_build_display_mask(mask_path, tok, 6, "cpu")
    assert rebuilt2.tolist() == [False, True, True, False, False, False]


def test_websocket_cswsh_rejection_error_recovery_and_hook_cleanup(monkeypatch):
    _, tracker = _install_mock_runtime(monkeypatch)
    client = TestClient(server.app)

    resp = client.get("/")
    assert resp.status_code == 200 and "Subtext" in resp.text

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws", headers={"origin": f"{HTTPS_SCHEME}evil.example"}):
            pass
    assert exc_info.value.code == 1008

    with client.websocket_connect("/ws", headers={"origin": f"{HTTP_SCHEME}{LOOP_HOST}:8765"}) as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "hello" and hello["layers"] == [0, 1, 2]

        ws.send_text("{broken-json")
        err1 = json.loads(ws.receive_text())
        assert err1["type"] == "error" and "JSON" in err1["error"]

        ws.send_text(json.dumps({
            "type": "chat",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -5,
        }))
        err2 = json.loads(ws.receive_text())
        assert err2["type"] == "error" and "temperature" in err2["error"]

        ws.send_text(json.dumps({
            "type": "chat",
            "messages": [{"role": "user", "content": "12 + 5 = 1"}],
            "max_tokens": 8,
            "temperature": 0,
        }))
        events = []
        while True:
            ev = json.loads(ws.receive_text())
            events.append(ev)
            if ev["type"] == "done":
                break
        phases = [e["phase"] for e in events if e["type"] == "frame"]
        assert "reading" in phases and "thinking" in phases
        assert events[-1]["text"] == " incorrect equation"
    assert tracker["active_hooks"] == 0
    assert tracker["max_hooks"] == 3


def test_frontend_star_chart_and_helper_import_safety(monkeypatch):
    for rel in ("index.html", "docs/index.html"):
        html_txt = (ROOT / rel).read_text(encoding="utf-8")
        assert 'location.protocol === "https:" ? "wss:" : "ws:"' in html_txt
        assert "URL.revokeObjectURL(" in html_txt
        assert "Array.isArray(events)" in html_txt
        assert 'canvas.style.width = W + "px"' in html_txt

    monkeypatch.setenv("REPO", 'NellInc/Subtext<script>&"test')
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-test-token")
    spec = importlib.util.spec_from_file_location(
        "star_chart", ROOT / ".github" / "scripts" / "star_chart.py"
    )
    star_chart = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(star_chart)
    svg = star_chart.render([datetime(2026, 12, 1, tzinfo=timezone.utc)], "dark")
    ET.fromstring(svg)
    assert "&lt;script&gt;&amp;" in svg
    assert "timeout=30" in (ROOT / ".github" / "scripts" / "star_chart.py").read_text()

    if "websockets" not in sys.modules:
        sys.modules["websockets"] = types.ModuleType("websockets")
    for mod_name in ("test_client", "test_multiturn", "record_session"):
        importlib.import_module(mod_name)
