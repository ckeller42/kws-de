"""Write a NEW raw clip cache from an existing one: drop TTS sources, add gated clips (E76).

The input cache is only read. The output must not exist yet, so `raw_clips_v3.pkl` can
never be overwritten by this script.

  --drop-engine say            drop every clip whose speaker id starts with "tts:say"
  --add DIR:ENGINE             add DIR/<label>/<voice>_<n>.wav as speaker "tts:ENGINE:<voice>"
  --verdicts FILE.tsv          keep an added clip only if every verdict file has a row
                               "<label>/<file>\tTrue" for it (one file per gate, e.g.
                               Whisper and Parakeet); a clip without a row is dropped

Added clips are resampled to 16 kHz and trimmed of leading/trailing silence (30 dB under
the peak), so the word sits at the start of the 1 s window instead of after it.

A voice named "m" + the first 8 hex digits of sha1(<speaker id>) of a cached speaker is a
clone of that speaker. It gets the id "tts:ENGINE:clone:<speaker id>", so the build keeps it
in the same split as the speaker's real clips (`kws_de.data.split_key`).

Usage:
  uv run --no-sync python scripts/cache-edit.py --cache raw_clips_v3.pkl \\
      --out raw_clips_v4.pkl --drop-engine say --add /path/magpie:magpie --verdicts w.tsv
"""

import argparse
import collections
import hashlib
import pickle
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from kws_de import config


def load_wav(p: Path) -> np.ndarray:
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != config.SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
    y, _ = librosa.effects.trim(y, top_db=30)
    return y.astype(np.float32)


def read_verdicts(files: list[str]) -> list[set[str]]:
    out = []
    for f in files:
        ok = set()
        for line in Path(f).read_text().splitlines():
            key, _, v = line.partition("\t")
            if v.split("\t")[0] == "True":
                ok.add(key)
        out.append(ok)
    return out


def clone_sources(clips: dict) -> dict[str, str]:
    """Hashed reference-voice name -> cached real speaker id."""
    real = {s for items in clips.values() for _, s in items if not s.startswith("tts:")}
    return {"m" + hashlib.sha1(s.encode()).hexdigest()[:8]: s for s in real}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="input cache name under DATA_DIR (read only)")
    ap.add_argument("--out", required=True, help="output cache name under DATA_DIR (must be new)")
    ap.add_argument("--drop-engine", action="append", default=[])
    ap.add_argument("--add", action="append", default=[], metavar="DIR:ENGINE")
    ap.add_argument("--verdicts", action="append", default=[])
    a = ap.parse_args()

    src, dst = config.DATA_DIR / a.cache, config.DATA_DIR / a.out
    if dst.exists() or dst == src:
        raise SystemExit(f"refusing to write {dst.name}: it exists")
    with open(src, "rb") as fh:
        cache = pickle.load(fh)
    clips = cache["clips"]

    dropped = collections.Counter()
    for e in a.drop_engine:
        for lbl, items in clips.items():
            keep = [(x, s) for x, s in items if not s.startswith(f"tts:{e}")]
            dropped[e] += len(items) - len(keep)
            clips[lbl] = keep

    verdicts = read_verdicts(a.verdicts)
    sources = clone_sources(clips)
    added = collections.Counter()
    for spec in a.add:
        d, _, engine = spec.rpartition(":")
        for p in sorted(Path(d).glob("*/*.wav")):
            lbl, key = p.parent.name, f"{p.parent.name}/{p.name}"
            if lbl not in clips or not all(key in v for v in verdicts):
                continue
            voice = p.stem.rsplit("_", 1)[0]
            if voice in sources:
                voice = f"clone:{sources[voice]}"
            clips[lbl].append((load_wav(p), f"tts:{engine}:{voice}"))
            added[engine, lbl] += 1

    cache["clips"] = clips
    cache["scanned"] = f"{cache.get('scanned')}|edit:{a.cache}"
    with open(dst, "wb") as fh:
        pickle.dump(cache, fh)
    print(f"wrote {dst.name}: dropped {dict(dropped)}")
    for (engine, lbl), n in sorted(added.items()):
        print(f"  added {engine:10} {lbl:16} {n}")


if __name__ == "__main__":
    main()
