"""CPU inference for the published multilingual Kimodo GGUF/ONNX models."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

MODEL_ID = "matsuxr/kimodo-gemma-multilingual"
REVISION = "40fe2b848023ca502943c651c31dd67baf99d635"
FILES = ("ardy-text-v4-Q8_0.gguf", "condition-head-v4.onnx", "kimodo-denoiser.onnx")
PREFIX = "task: sentence similarity | query: "
FPS = 30
PARENTS = (-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13,
           3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28)


def model_paths(directory=None):
    if directory is None:
        return [Path(hf_hub_download(MODEL_ID, f, revision=REVISION)) for f in FILES]
    paths = [Path(directory) / f for f in FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def schedule(steps):
    """Cosine training schedule, respaced to the requested DDIM step count."""
    if not 2 <= steps <= 1000:
        raise ValueError("steps must be 2–1000")
    t = np.arange(1001, dtype=np.float64) / 1000
    bar = np.cos((t + .008) / 1.008 * np.pi / 2) ** 2
    beta = np.minimum(1 - bar[1:] / bar[:-1], .999).astype(np.float32)
    alpha = np.cumprod(1 - beta, dtype=np.float64).astype(np.float32)
    indices = np.rint(np.arange(steps, dtype=np.float32) * np.float32(999 / (steps - 1))).astype(np.int64)
    chosen = alpha[indices]
    previous = np.r_[np.float32(1), chosen[:-1]]
    respaced = np.cumprod(1 - (1 - chosen / previous), dtype=np.float64).astype(np.float32)
    return indices, np.maximum(respaced, np.float32(1e-9))


def posed_joints(pose, reference):
    """Decode SOMA30 global 6D rotations and rest-joint offsets to XYZ positions."""
    pose = np.asarray(pose, dtype=np.float32).reshape(-1, 187)
    reference = np.asarray(reference, dtype=np.float32).reshape(30, 3)
    rot = pose[:, 3:183].reshape(-1, 30, 6)
    x = rot[..., :3]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    z = np.cross(x, rot[..., 3:])
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    matrix = np.stack((x, np.cross(z, x), z), axis=-1)
    joints = np.empty((len(pose), 30, 3), np.float32)
    joints[:, 0] = pose[:, :3]
    for j, parent in enumerate(PARENTS[1:], 1):
        joints[:, j] = joints[:, parent] + matrix[:, parent] @ (reference[j] - reference[parent])
    return joints


class MotionGenerator:
    """Owns one loopback llama.cpp process and two ONNX Runtime sessions."""

    def __init__(self, model_dir=None, llama_server="llama-server", threads=2):
        if threads < 1:
            raise ValueError("threads must be positive")
        gguf, head, denoiser = model_paths(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # Keeps the large model's memory footprint bounded on CPU Basic.
        options.enable_cpu_mem_arena = False
        self.head = ort.InferenceSession(str(head), options, providers=["CPUExecutionProvider"])
        self.denoiser = ort.InferenceSession(str(denoiser), options, providers=["CPUExecutionProvider"])
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.process = subprocess.Popen([
            str(llama_server), "-m", str(gguf), "--alias", "kimodo-text",
            "--embedding", "--pooling", "mean", "-ngl", "0",
            "-t", str(threads), "-c", "128", "-b", "128", "-ub", "128",
            "-np", "1", "--host", "127.0.0.1", "--port", str(port),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(180):
                if self.process.poll() is not None:
                    raise RuntimeError("llama-server exited; use llama.cpp b13006 or compatible")
                try:
                    with urlopen(self.url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError("llama-server did not become ready")
        except BaseException:
            self.close()
            raise

    def _request(self, path, payload):
        request = Request(self.url + path, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    def encode(self, text):
        if not text.strip():
            return np.zeros((1, 2048), np.float32)
        tokens = self._request("/tokenize", {
            "content": PREFIX + text, "add_special": True, "parse_special": False,
        })["tokens"]
        tokens = tokens if len(tokens) <= 128 else tokens[:127] + tokens[-1:]
        result = self._request("/v1/embeddings", {"input": [tokens], "model": "kimodo-text"})
        embedding = np.asarray(result["data"][0]["embedding"], dtype=np.float32).reshape(1, 768)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid embedding")
        condition = self.head.run(["condition"], {"embedding": embedding / norm})[0]
        if condition.shape != (1, 2048) or not np.isfinite(condition).all():
            raise ValueError("Invalid condition")
        return condition

    def generate(self, text, seconds=4, steps=100, seed=0, progress=None):
        if not 1 <= seconds <= 8:
            raise ValueError("seconds must be 1–8")
        frames = round(seconds * FPS)
        indices, alpha = schedule(steps)
        condition = self.encode(text)[:, None, :]
        motion = np.random.default_rng(seed).standard_normal((1, frames, 366), dtype=np.float32)
        for i in range(steps - 1, -1, -1):
            inputs = {"motion": motion, "condition": condition,
                      "timestep": np.array([indices[i]], np.int64)}
            if i:
                clean = self.denoiser.run(["clean"], inputs)[0]
                a, prev = alpha[i], alpha[i-1]
                noise = (motion / np.sqrt(a) - clean) / np.sqrt((1 - a) / a)
                motion = np.sqrt(prev) * clean + np.sqrt(1 - prev) * noise
            else:
                pose, reference = self.denoiser.run(["pose", "reference"], inputs)
            if progress:
                progress(steps - i, steps)
        pose = pose.reshape(frames, 187)
        reference = reference.reshape(30, 3)
        joints = posed_joints(pose, reference)
        if not all(np.isfinite(x).all() for x in (pose, reference, joints)):
            raise ValueError("Invalid motion")
        return {"pose": pose, "reference": reference, "joints": joints,
                "fps": np.int32(FPS), "parents": np.asarray(PARENTS, np.int32)}

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--llama-server", default=os.getenv("LLAMA_SERVER", "llama-server"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("motion.npz"))
    args = parser.parse_args()
    with MotionGenerator(args.model_dir, args.llama_server, args.threads) as generator:
        result = generator.generate(args.text, args.seconds, args.steps, args.seed,
                                    lambda n, total: print(f"{n}/{total}", flush=True))
    np.savez_compressed(args.output, **result)
    print(args.output)


if __name__ == "__main__":
    main()
