"""Turns text into 384 numbers (an embedding) with all-MiniLM-L6-v2. Runs on a normal CPU, without PyTorch."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from tokenizers import Tokenizer

REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"  # fixed version, so results do not change later
URL = f"https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/{REVISION}/"
FILES = {
    "onnx/model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}
FOLDER = Path(__file__).parent / "model_cache"


def _get(name):
    path = FOLDER / Path(name).name
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        reply = requests.get(URL + name, timeout=120)
        reply.raise_for_status()
        if hashlib.sha256(reply.content).hexdigest() != FILES[name]:
            raise RuntimeError(f"{name}: the downloaded file is not the expected one")
        part = path.with_suffix(".part")
        part.write_bytes(reply.content)
        part.replace(path)
    return str(path)


@lru_cache(maxsize=1)
def _load():
    tokenizer = Tokenizer.from_file(_get("tokenizer.json"))
    tokenizer.enable_truncation(128)
    tokenizer.enable_padding()
    return tokenizer, ort.InferenceSession(_get("onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])


def embed(texts, batch=64):
    tokenizer, session = _load()
    out = np.zeros((len(texts), 384), np.float32)
    order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths together: less padding
    for start in range(0, len(texts), batch):
        rows = order[start:start + batch]
        encoded = tokenizer.encode_batch([texts[i] for i in rows])
        ids = np.array([e.ids for e in encoded], np.int64)
        mask = np.array([e.attention_mask for e in encoded], np.int64)
        hidden = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        out[rows] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    return out
