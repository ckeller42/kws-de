import hashlib
import importlib.util
import pathlib
import pickle
import sys

import numpy as np
import pytest
import soundfile as sf

from kws_de import config
from kws_de.data import split_three_way

_SPEC = importlib.util.spec_from_file_location(
    "cache_edit", pathlib.Path(__file__).parent.parent / "scripts" / "cache-edit.py"
)
cache_edit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cache_edit)


def test_drops_engine_adds_gated_clips_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    clip = np.zeros(4, np.float32)
    clips = {"an": [(clip, "tts:say:Anna"), (clip, "tts:piper:x"), (clip, "spkA")]}
    (tmp_path / "in.pkl").write_bytes(pickle.dumps({"clips": clips}))
    clone = "m" + hashlib.sha1(b"spkA").hexdigest()[:8]
    (tmp_path / "gen" / "an").mkdir(parents=True)
    tone = np.sin(np.arange(24000) / 10).astype(np.float32)
    for name in (f"{clone}_0", "Mia_0", "Mia_1", "Mia_2"):
        sf.write(tmp_path / "gen" / "an" / f"{name}.wav", tone, 24000)
    # Mia_1 is rejected, Mia_2 has no row: both must stay out
    (tmp_path / "v.tsv").write_text(
        f"an/{clone}_0.wav\tTrue\tNone\nan/Mia_0.wav\tTrue\tNone\nan/Mia_1.wav\tFalse\tx\n"
    )
    argv = "cache-edit --cache in.pkl --out out.pkl --drop-engine say".split()
    argv += ["--add", f"{tmp_path / 'gen'}:eng", "--verdicts", str(tmp_path / "v.tsv")]
    monkeypatch.setattr(sys, "argv", argv)
    cache_edit.main()

    out = pickle.loads((tmp_path / "out.pkl").read_bytes())["clips"]["an"]  # noqa: S301
    assert sorted(s for _, s in out) == ["spkA", "tts:eng:Mia", "tts:eng:clone:spkA", "tts:piper:x"]
    assert abs(len(out[-1][0]) - config.SAMPLE_RATE) < 400  # 24 kHz second -> 16 kHz second
    with pytest.raises(SystemExit):
        cache_edit.main()


def test_clone_follows_its_source_speaker_and_leaves_the_draw_unchanged():
    real = {"an": [(i, f"s{i}") for i in range(20)]}
    both = {"an": real["an"] + [(i, f"tts:eng:clone:s{i}") for i in range(20)]}
    for seed in range(5):
        a = split_three_way(real, np.random.default_rng(seed), keep_speaker=True)
        b = split_three_way(both, np.random.default_rng(seed), keep_speaker=True)
        for x, y in zip(a, b, strict=True):
            src = {s for _, s in x["an"]}
            assert {s for _, s in y["an"]} == src | {f"tts:eng:clone:{s}" for s in src}
