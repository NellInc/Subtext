# Subtext — live Jacobian-lens thought streaming for a local model.
#
# Loads Qwen3.5-4B + Anthropic/Neuronpedia's pre-fitted Jacobian lens, serves
# a chat websocket. For every token — both while READING your message and while
# GENERATING its reply — it reads the residual stream at a spread of layers,
# transports each through J_l into the final-layer basis, decodes to vocabulary
# words, and streams the top "silent words" to the browser.
#
# Run:  python server.py   → http://localhost:8765

import asyncio
from contextlib import asynccontextmanager
import json
import math
import os
import pathlib
import re
from urllib.parse import urlsplit

import torch
import transformers
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import jlens
from jlens.vis import _meaningful_token_mask

MODEL_NAME = "Qwen/Qwen3.5-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_REVISION = "qwen-n1000"
LENS_FILE = "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt"

HERE = pathlib.Path(__file__).parent
PORT = 8765
TOPK_PER_LAYER = 8
MAX_WORDS_PER_FRAME = 14
MAX_TOKENS_CAP = 512
# Fractions of network depth to read out at. Sparse early (reading), dense in
# the middle (the workspace), one near the end (about to speak).
LAYER_FRACS = [0.12, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93]
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}

DEVICE: str | None = None
DTYPE = None
hf_model = None
tokenizer = None
model = None
lens = None
n_layers: int = 0
VIZ_LAYERS: list[int] = []
LAYER_DEPTH: dict[int, float] = {}
display_mask = None
inference_lock = asyncio.Lock()


def pick_device() -> tuple[str, object]:
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    # bf16 matmuls are slow/patchy on CPU; use fp32 there.
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    return dev, dt


def load_or_build_display_mask(
    mask_path: pathlib.Path, tok, vocab_size: int, device: str
):
    """Load cached word-initial ASCII token mask if its shape/dtype match the
    active vocabulary, otherwise rebuild and atomically persist it."""
    if mask_path.exists():
        try:
            cached = torch.load(mask_path, weights_only=True)
            if (
                isinstance(cached, torch.Tensor)
                and cached.dtype == torch.bool
                and tuple(cached.shape) == (vocab_size,)
            ):
                return cached.to(device)
            print(
                f"[subtext] token_mask.pt shape/dtype mismatch "
                f"(got {getattr(cached, 'shape', None)}/{getattr(cached, 'dtype', None)}, "
                f"expected ({vocab_size},)/bool); rebuilding ..."
            )
        except Exception as exc:
            print(f"[subtext] corrupt token_mask.pt ({exc}); rebuilding ...")

    print("[subtext] building word-like token mask (one-time, ~1 min) ...")
    mask = _meaningful_token_mask(tok, vocab_size, torch.device("cpu"))
    for tid in mask.nonzero().flatten().tolist():
        raw = tok.decode([tid])
        s = raw.strip()
        # Word-START tokens only (leading space in Qwen's vocab): subword
        # continuations like "itude" (from cert-itude) are fragments, not
        # thoughts, and displaying them is misleading.
        if not (
            raw.startswith(" ")
            and s.isascii()
            and re.match(r"^[A-Za-z][A-Za-z'\-]+$", s)
            and len(s) > 2
        ):
            mask[tid] = False
    tmp_path = mask_path.with_suffix(".pt.tmp")
    torch.save(mask, tmp_path)
    os.replace(tmp_path, mask_path)
    return mask.to(device)


def init_runtime() -> None:
    """Initialize model, Jacobian lens, layer mapping, and display mask once."""
    global DEVICE, DTYPE, hf_model, tokenizer, model, lens
    global n_layers, VIZ_LAYERS, LAYER_DEPTH, display_mask

    if hf_model is not None and lens is not None and display_mask is not None:
        return

    DEVICE, DTYPE = pick_device()
    print(
        f"[subtext] loading {MODEL_NAME} "
        f"({'bf16' if DTYPE == torch.bfloat16 else 'fp32'}, {DEVICE}) ..."
    )
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=DTYPE
    ).to(DEVICE)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    model = jlens.from_hf(hf_model, tokenizer)

    print("[subtext] loading pre-fitted Jacobian lens ...")
    lens = jlens.JacobianLens.from_pretrained(
        LENS_REPO, filename=LENS_FILE, revision=LENS_REVISION
    )

    n_layers = model.n_layers
    denom = max(n_layers - 1, 1)
    wanted = [round(f * denom) for f in LAYER_FRACS]
    VIZ_LAYERS = sorted(
        {min(lens.source_layers, key=lambda s, w=w: abs(s - w)) for w in wanted}
    )
    LAYER_DEPTH = {l: l / denom for l in VIZ_LAYERS}
    print(f"[subtext] reading layers {VIZ_LAYERS} of {n_layers}")

    # Keep only the layers we use, resident on the device.
    lens.jacobians = {l: lens.jacobians[l].to(DEVICE) for l in VIZ_LAYERS}

    mask_path = HERE / "token_mask.pt"
    vocab_size = hf_model.get_output_embeddings().weight.shape[0]
    display_mask = load_or_build_display_mask(mask_path, tokenizer, vocab_size, DEVICE)
    print(f"[subtext] display vocabulary: {int(display_mask.sum())} word tokens")


def is_allowed_origin(origin: str | None, host_header: str | None = None) -> bool:
    """Reject cross-site browser WebSocket hijacking while allowing local CLI
    clients (no Origin header), loopback origins, and configured allowlists."""
    if origin is None:
        return True
    configured = {
        o.strip()
        for o in os.environ.get("SUBTEXT_ALLOWED_ORIGINS", "").split(",")
        if o.strip()
    }
    if origin in configured:
        return True
    if origin == "null":
        return os.environ.get("SUBTEXT_ALLOW_FILE_ORIGIN") == "1"
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.hostname.lower() in _LOOPBACK_HOSTS:
        return True
    if host_header and parsed.netloc.lower() == host_header.strip().lower():
        return True
    return False


def validate_chat_request(req: object) -> tuple[list[dict], int, float]:
    """Validate and normalize an incoming WebSocket chat request."""
    if not isinstance(req, dict):
        raise ValueError("request payload must be a JSON object")
    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    cleaned: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        content = m.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("each message requires valid role and string content")
        cleaned.append({"role": role, "content": content})
    if not any(m["content"].strip() for m in cleaned):
        raise ValueError("messages must not all be empty")

    raw_max = req.get("max_tokens", 220)
    if isinstance(raw_max, bool) or not isinstance(raw_max, (int, float, str)):
        raise ValueError("max_tokens must be an integer")
    max_new = int(raw_max)
    if max_new < 1:
        raise ValueError("max_tokens must be >= 1")
    max_new = min(max_new, MAX_TOKENS_CAP)

    raw_temp = req.get("temperature", 0.8)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float, str)):
        raise ValueError("temperature must be numeric")
    temperature = float(raw_temp)
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be a finite number >= 0")

    return cleaned, max_new, temperature


def sample_next_token(logits: torch.Tensor, temperature: float) -> int:
    """Sample next token with top-p 0.95, or greedy argmax when temperature == 0."""
    if temperature <= 1e-6:
        return int(logits[0].argmax(-1).item())
    probs = torch.softmax(logits.float() / temperature, -1)
    sp, si = probs.sort(descending=True)
    keep = sp.cumsum(-1) - sp < 0.95
    sp = sp * keep
    total = float(sp.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        return int(si[0, 0].item())
    return int(si[0, torch.multinomial(sp[0] / total, 1)].item())


class ResidualCatcher:
    """Forward hooks on the chosen decoder blocks; keeps each block's output
    hidden states from the most recent forward."""

    def __init__(self, layers, indices):
        self.acts: dict[int, torch.Tensor] = {}
        self._handles = [
            layers[i].register_forward_hook(self._make(i)) for i in indices
        ]

    def _make(self, i):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.acts[i] = h.detach()
        return hook

    def close(self):
        for h in self._handles:
            h.remove()


@torch.no_grad()
def readout(residuals: dict[int, torch.Tensor], position: int) -> list[dict]:
    """Aggregate lens top-k across layers into one frame's thought list.

    residuals: {layer: [1, seq, d_model]}; position indexes into seq.
    Returns [{w, p, d}]: word, strength (max prob across layers, normalised
    per frame client-side), depth (probability-weighted mean layer fraction).
    """
    words: dict[str, dict] = {}
    for layer in VIZ_LAYERS:
        h = residuals[layer][0, position].float()
        transported = lens.transport(h, layer)
        logits = model.unembed(transported).float()
        probs = torch.softmax(logits, -1)
        probs = probs.masked_fill(~display_mask, 0.0)
        k = min(TOPK_PER_LAYER, int(probs.shape[-1]))
        top = probs.topk(k)
        for p, tid in zip(top.values.tolist(), top.indices.tolist()):
            if p <= 0.0:
                continue
            w = tokenizer.decode([tid]).strip().lower()
            if not w:
                continue
            e = words.setdefault(w, {"p": 0.0, "pd": 0.0, "psum": 0.0, "prof": {}})
            e["p"] = max(e["p"], p)
            e["pd"] += p * LAYER_DEPTH[layer]
            e["psum"] += p
            e["prof"][layer] = max(e["prof"].get(layer, 0.0), p)
    out = [
        {
            "w": w, "p": round(e["p"], 5), "d": round(e["pd"] / e["psum"], 3),
            "prof": [[l, round(p, 5)] for l, p in sorted(e["prof"].items())],
        }
        for w, e in words.items()
    ]
    out.sort(key=lambda x: -x["p"])
    return out[:MAX_WORDS_PER_FRAME]


def _template_ids(messages: list[dict], add_gen: bool) -> torch.Tensor:
    out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_gen, return_tensors="pt",
        enable_thinking=False,
    )
    return out if isinstance(out, torch.Tensor) else out["input_ids"]


def encode_chat(messages: list[dict]) -> tuple[torch.Tensor, int]:
    """Tokenize the conversation; return (input_ids, index where the newest
    user message starts) so the reading phase covers just what was typed."""
    ids = _template_ids(messages, True).to(model.input_device)
    if ids.shape[1] == 0:
        raise ValueError("tokenized prompt is empty")
    prev = (_template_ids(messages[:-1], False)
            if len(messages) > 1 else torch.zeros(1, 0, dtype=torch.long))
    return ids, min(prev.shape[1], ids.shape[1] - 1)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("SUBTEXT_SKIP_INIT") != "1":
        init_runtime()
    yield


app = FastAPI(lifespan=_lifespan)


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.websocket("/ws")
async def ws_chat(ws: WebSocket):
    origin = ws.headers.get("origin")
    host_hdr = ws.headers.get("host")
    if not is_allowed_origin(origin, host_hdr):
        await ws.close(code=1008)
        return

    init_runtime()
    await ws.accept()
    await ws.send_text(json.dumps({
        "type": "hello", "model": MODEL_NAME.split("/")[-1],
        "n_layers": n_layers, "layers": VIZ_LAYERS,
    }))
    try:
        while True:
            raw_msg = await ws.receive_text()
            try:
                req = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "error", "error": "invalid JSON"}))
                continue
            if not isinstance(req, dict) or req.get("type") != "chat":
                continue
            try:
                messages, max_new, temperature = validate_chat_request(req)
            except (ValueError, TypeError) as exc:
                await ws.send_text(json.dumps({"type": "error", "error": str(exc)}))
                continue

            # Serialize forward-hook attachment + stateful KV-cache passes across clients.
            async with inference_lock:
                input_ids, read_from = encode_chat(messages)
                catcher = ResidualCatcher(model.layers, VIZ_LAYERS)
                try:
                    # ---- phase 1: READING — one prefill pass, lens at each
                    # position of the user's newest message.
                    with torch.no_grad():
                        out = hf_model(input_ids=input_ids, use_cache=True)
                    cache = out.past_key_values
                    resids = dict(catcher.acts)
                    for pos in range(read_from, input_ids.shape[1]):
                        tok_text = tokenizer.decode([input_ids[0, pos].item()])
                        frame = {
                            "type": "frame", "phase": "reading", "tok": tok_text,
                            "thoughts": readout(resids, pos),
                        }
                        await ws.send_text(json.dumps(frame))
                        await asyncio.sleep(0)  # yield to the event loop

                    # ---- phase 2: THINKING/SPEAKING — token-by-token decode with
                    # KV cache; lens on the newest position each step.
                    eos_ids = hf_model.generation_config.eos_token_id
                    if eos_ids is None:
                        eos_set = set()
                    elif isinstance(eos_ids, list):
                        eos_set = set(eos_ids)
                    else:
                        eos_set = {eos_ids}
                    logits = out.logits[:, -1]
                    reply_ids: list[int] = []
                    for _ in range(max_new):
                        nxt = sample_next_token(logits, temperature)
                        if nxt in eos_set:
                            break
                        reply_ids.append(nxt)
                        with torch.no_grad():
                            out = hf_model(
                                input_ids=torch.tensor([[nxt]], device=model.input_device),
                                past_key_values=cache, use_cache=True,
                            )
                        cache = out.past_key_values
                        logits = out.logits[:, -1]
                        frame = {
                            "type": "frame", "phase": "thinking",
                            "out": tokenizer.decode([nxt]),
                            "thoughts": readout(catcher.acts, -1),
                        }
                        await ws.send_text(json.dumps(frame))
                        await asyncio.sleep(0)

                    await ws.send_text(json.dumps({
                        "type": "done",
                        "text": tokenizer.decode(reply_ids, skip_special_tokens=True),
                    }))
                finally:
                    catcher.close()
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    init_runtime()
    print(f"[subtext] ready -> http://localhost:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
