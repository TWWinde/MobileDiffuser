#!/usr/bin/env python3
"""Produce the SD3 CLIP-only conditioning exactly as the Swift StableDiffusion3Pipeline does
(no T5 resources -> T5 slot = 77 zero tokens):

  tokens  : port of swift BPETokenizer (lower-case, split on ' ', BOS + BPE + EOS, pad to 77 with
            '<|endoftext|>' for TextEncoder and '!' for TextEncoder2)
  encoders: the compiled Core ML TextEncoder / TextEncoder2 of a resource folder, each run in its own
            process by the native run_io_probe binary (cpuAndNeuralEngine like the CLI)
  hidden  : concat([h1 768, h2 1280, zeros 2048], -1) -> [1,4096,1,77] ++ zeros[1,4096,1,77] -> [1,4096,1,154]
  pooled  : concat([p1 768, p2 1280]) -> [1,2048,1,1]

Usage: encode_sd3_prompts_coreml.py <resource_dir> <out_dir> <id>=<prompt> [...]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PROBE = Path(__file__).resolve().parent.parent / "sd35m_probe/bin/run_io_probe"


class SwiftBPE:
    def __init__(self, vocab: Path, merges: Path, pad="<|endoftext|>"):
        self.vocab = json.loads(vocab.read_text())
        self.merges = {}
        for idx, line in enumerate(merges.read_bytes().split(b"\n")):
            if not line or line.startswith(b"#"):
                continue
            a, b = line.decode("utf-8").split(" ")
            self.merges[(a, b)] = idx
        self.pad = pad

    def encode_word(self, word):
        toks = list(word)
        toks[-1] = toks[-1] + "</w>"
        while True:
            pairs = {(a, b) for a, b in zip(toks, toks[1:])}
            cand = [p for p in pairs if p in self.merges]
            if not cand:
                return toks
            first, second = min(cand, key=lambda p: self.merges[p])
            new, i = [], 0
            while i < len(toks):
                try:
                    j = toks.index(first, i)
                except ValueError:
                    new.extend(toks[i:]); break
                new.extend(toks[i:j])
                if i < len(toks) - 1:
                    if j + 1 >= len(toks):
                        raise RuntimeError("swift BPETokenizer.update would index out of range here")
                    if toks[j + 1] == second:
                        new.append(first + second); i = j + 2; continue
                new.append(first); i = j + 1
            toks = new

    def tokenize(self, text, n=77):
        words = [w for w in text.strip().lower().split(" ") if w]
        toks = ["<|startoftext|>"] + [t for w in words for t in self.encode_word(w)] + ["<|endoftext|>"]
        if len(toks) < n:
            toks += [self.pad] * (n - len(toks))
        unk = self.vocab.get("<|endoftext|>", 0)
        ids = [self.vocab.get(t, unk) for t in toks][:n]
        return toks, ids


def run_encoder(model: Path, ids, io: Path, tag: str):
    io.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype=np.float32).reshape(1, 77).tofile(io / "in_input_ids.bin")
    env = dict(os.environ, UNITS="ane")
    r = subprocess.run([str(PROBE), str(model), str(io), tag, "1"], env=env, capture_output=True, text=True)
    print(r.stdout.strip())
    if "ERROR" in r.stdout or r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return (np.fromfile(io / f"{tag}_hidden_embeds.bin", dtype=np.float32),
            np.fromfile(io / f"{tag}_pooled_outputs.bin", dtype=np.float32))


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok1 = SwiftBPE(res / "vocab.json", res / "merges.txt")
    tok2 = SwiftBPE(res / "vocab.json", res / "merges.txt", pad="!")
    for spec in sys.argv[3:]:
        pid, prompt = spec.split("=", 1)
        t1, ids1 = tok1.tokenize(prompt)
        _, ids2 = tok2.tokenize(prompt)
        n_real = sum(1 for t in t1 if t != "<|endoftext|>") + 1
        print(f"[{pid}] {n_real} tokens: {' '.join(t1[:n_real])}")
        h1, p1 = run_encoder(res / "TextEncoder.mlmodelc", ids1, out / f"io_{pid}_te1", "te1")
        h2, p2 = run_encoder(res / "TextEncoder2.mlmodelc", ids2, out / f"io_{pid}_te2", "te2")
        h1, h2 = h1.reshape(1, 77, 768), h2.reshape(1, 77, 1280)
        clip = np.concatenate([h1, h2, np.zeros((1, 77, 2048), np.float32)], axis=2)  # [1,77,4096]
        clip = clip.transpose(0, 2, 1)[:, :, None, :]                                 # [1,4096,1,77]
        hidden = np.concatenate([clip, np.zeros((1, 4096, 1, 77), np.float32)], axis=3)
        pooled = np.concatenate([p1.reshape(1, 768), p2.reshape(1, 1280)], axis=1).reshape(1, 2048, 1, 1)
        np.savez(out / f"{pid}.npz", hidden=hidden, pooled=pooled, ids1=np.array(ids1), ids2=np.array(ids2),
                 prompt=np.array(prompt))
        print(f"[{pid}] hidden {hidden.shape} absmax {np.abs(hidden).max():.3f} pooled absmax {np.abs(pooled).max():.3f} "
              f"finite {np.isfinite(hidden).all() and np.isfinite(pooled).all()}")


if __name__ == "__main__":
    main()
