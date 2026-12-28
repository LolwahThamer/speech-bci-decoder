"""Decode the 24 held-out demo recordings on a CPU, without the full dataset.

Runs the exported ONNX model, then CTC greedy decoding and the bigram word decoder,
and checks every output against the PyTorch predictions saved by the notebook.

    pip install -r requirements.txt
    python scripts/decode_demo.py             # all 24 recordings
    python scripts/decode_demo.py --trial 3   # one recording, with its phonemes
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

MODEL_DIR = Path(__file__).resolve().parents[1] / "docs" / "model"
N_FEATURES = 512
BLANK, WORD_BOUNDARY = 0, 40


def load_json(name):
    return json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))


def ctc_greedy(logp):
    """Most likely class per frame, then merge repeats and drop blanks."""
    out, prev = [], None
    for p in logp.argmax(-1).tolist():
        if p != prev and p != BLANK:
            out.append(p)
        prev = p
    return out


def split_words(phonemes):
    words, current = [], []
    for p in phonemes:
        if p == WORD_BOUNDARY:
            if current:
                words.append(current)
            current = []
        else:
            current.append(p)
    return words + [current] if current else words


class BigramDecoder:
    """Viterbi search over the closest lexicon words, scored by a bigram language model."""

    def __init__(self, lexicon, lm):
        self.pronunciations = [row[0] for row in lexicon]
        self.words = [row[1] for row in lexicon]
        self.lm = lm

    def log_p(self, word, prev):
        lm = self.lm
        unigram = (lm["uni"].get(word, 0) + 1) / (lm["N"] + lm["V"])
        return math.log((lm["bi"].get(f"{prev} {word}", 0) + lm["beta"] * unigram)
                        / (lm["ctx"].get(prev, 0) + lm["beta"]))

    def candidates(self, chunk):
        query = "".join(chr(65 + p) for p in chunk)
        hits = process.extract(query, self.pronunciations, scorer=Levenshtein.distance, limit=self.lm["k"])
        nearest, found = hits[0][1], {}
        for _, dist, i in hits:
            if dist <= nearest + 1:
                found.setdefault(self.words[i], dist)
        return list(found.items())

    def decode(self, phonemes):
        paths = {"<s>": (0.0, [])}                  # last word -> (score, words so far)
        for chunk in split_words(phonemes):
            new = {}
            for word, dist in self.candidates(chunk):
                prev = max(paths, key=lambda w: paths[w][0] + self.log_p(word, w))
                score, words = paths[prev]
                new[word] = (score + self.log_p(word, prev) - self.lm["alpha"] * dist, words + [word])
            paths = new
        return max(paths.values(), key=lambda s: s[0])[1]


def main():
    parser = argparse.ArgumentParser(description="Decode the bundled held-out recordings.")
    parser.add_argument("--trial", type=int, help="index of one recording (0-23)")
    args = parser.parse_args()

    meta = load_json("trials.json")
    decoder = BigramDecoder(load_json("lexicon.json"), load_json("lm.json"))
    session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])

    indices = range(len(meta["trials"]))
    if args.trial is not None:
        if args.trial not in indices:
            parser.error(f"--trial must be between 0 and {len(indices) - 1}")
        indices = [args.trial]

    p_err = p_len = w_err = w_len = same = 0
    for i in indices:
        trial = meta["trials"][i]
        x = np.fromfile(MODEL_DIR / trial["file"], dtype="<f2").reshape(1, trial["T"], N_FEATURES)
        logp = session.run(None, {"x": x.astype(np.float32), "day": np.array([trial["day"]], dtype=np.int64)})[0][0]
        phonemes = ctc_greedy(logp)
        words, target = decoder.decode(phonemes), trial["sentence"].split()

        p_err += Levenshtein.distance(phonemes, trial["phonemes"]); p_len += len(trial["phonemes"])
        w_err += Levenshtein.distance(words, target); w_len += len(target)
        same += phonemes == trial["py_pred"] and words == trial["py_words"]

        print(f"[{i:02d}] {trial['date']}\n     prompted: {trial['sentence']}\n     decoded:  {' '.join(words)}")
        if args.trial is not None:
            print("     phonemes:", " ".join(meta["phonemes"][p] for p in phonemes))

    print(f"\nPER {p_err / p_len:.1%} | WER {w_err / w_len:.1%} on {len(indices)} recording(s)")
    print(f"Identical to the notebook's PyTorch output: {same}/{len(indices)}")
    return 0 if same == len(indices) else 1


if __name__ == "__main__":
    raise SystemExit(main())
