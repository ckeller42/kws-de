import pathlib
import re

import numpy as np

from kws_de import config, features, firmware_gen


def test_negative_prompts_contain_no_command_words():
    vocab = {w.lower() for w in config.DEVICES + config.ZONES + config.ACTIONS}
    assert len(config.NEGATIVE_PROMPTS) >= 15
    for p in config.NEGATIVE_PROMPTS:
        assert not (set(p.lower().split()) & vocab), p


def test_negative_prompts_exclude_fused_scene_trigger_words():
    # Leseratte/Nachtlicht are single unbroken words -- a negative_windows() 1s
    # hop window could isolate one whole, giving the eventual positive class a
    # contradictory _unknown_-labelled duplicate of itself once promoted (see
    # config.SCENE_TRIGGERS' comment). The two-word triggers (Gute Nacht/Guten
    # Morgen) are deliberately NOT guarded here: their internal word boundary
    # and a sentence's surrounding prosody make an exact-length hop-window
    # isolation less likely, and greeting-phrase negatives are valuable enough
    # to keep despite the residual risk.
    single_word_triggers = {"leseratte", "nachtlicht"}
    for p in config.NEGATIVE_PROMPTS:
        assert not (set(p.lower().split()) & single_word_triggers), p


def test_everyday_prompts_are_new_and_pass_the_negatives_gate():
    """The Alltag set (#141): no command word (QC's own gate), no scene trigger,
    no sentence the negative set already has, and slugs that file apart."""
    from kws_de.qc import content_gate, normalise, vocab

    everyday = config.EVERYDAY_PROMPTS
    slugs = {firmware_gen.slug(p) for p in everyday}
    assert len(slugs) == len(everyday) == 60
    assert not slugs & {firmware_gen.slug(p) for p in config.NEGATIVE_PROMPTS}
    triggers = {firmware_gen.slug(t) for t in config.SCENE_TRIGGER_PROMPTS.values()}
    for p in everyday:
        assert content_gate("negatives", "", p) == (1.0, None), p
        assert not set(normalise(p)) & set(vocab()), p
        assert not any(t in firmware_gen.slug(p) for t in triggers), p


def test_slug_is_ascii_and_stable():
    assert firmware_gen.slug("Kühlschrank") == "kuehlschrank"
    assert firmware_gen.slug("Licht Außen an") == "licht-aussen-an"
    assert firmware_gen.slug("wie spät ist es") == "wie-spaet-ist-es"
    assert re.fullmatch(r"[a-z0-9-]+", firmware_gen.slug("Straße  weiß"))


def test_prompt_sets_cover_labels_and_catalog():
    words, sentences, negs, wake, elicit, scene = firmware_gen.prompt_sets()
    assert [w for w, _ in words] == [
        label for label in config.COMMAND_LABELS if not label.startswith("_")
    ]
    assert len(sentences) == len(firmware_gen.build_catalog())
    assert len(negs) == len(config.NEGATIVE_PROMPTS)
    assert len({s for _, s in words + sentences + negs}) == len(words + sentences + negs)
    wake_prompt = (config.WAKE_WORD, firmware_gen.slug(config.WAKE_WORD))
    assert wake == [wake_prompt] * config.WAKE_PROMPT_REPEATS


def test_elicit_prompts_match_situations_and_parse_to_the_expected_intent():
    """Every Situationen entry emits (scene, slug-of-intent, intent text); the
    intent text is exactly what kws_de.qc's field-style parse would derive from
    the speaker's answer, so a speaker who says the expected intent scores a
    match (see qc.field_intent, used by expected_match)."""
    from kws_de.grammar import Intent
    from kws_de.qc import field_intent, normalise

    _, _, _, _, elicit, _ = firmware_gen.prompt_sets()
    assert len(elicit) == len(config.SITUATIONS) >= 25
    for (scene, slug, intent), (want_scene, want_intent) in zip(
        elicit, config.SITUATIONS, strict=True
    ):
        assert scene == want_scene
        assert intent == want_intent
        assert slug == firmware_gen.slug(want_intent)
        got = field_intent(normalise(intent))
        assert isinstance(got, Intent), (intent, got)


def test_light_prompts_say_the_wake_word_and_parse_to_licht_an_aus():
    """The Licht set (#136): each display starts with the wake word, and its
    expected intent parses (the QC elicit path) to Licht an / Licht aus."""
    from kws_de.grammar import Intent
    from kws_de.qc import field_intent, normalise

    light = firmware_gen.light_prompts()
    assert [i for _, _, i in light] == ["Licht an", "Licht aus"]
    for display, slug, intent in light:
        assert display.startswith(config.WAKE_WORD)
        assert slug == firmware_gen.slug(display)
        assert field_intent(normalise(intent)) == Intent("Licht", None, intent.split()[1])


def test_scene_prompts_are_the_trigger_spellings_slugged_and_qc_recovers_the_token():
    """The scene set emits (display, slug) for each config.SCENE_TRIGGER_PROMPTS
    spelling; the slug comes from the spelling, and kws_de.qc.scene_trigger_token
    round-trips the display text back to its config.SCENE_TRIGGERS key so a take
    files under approved/scene/<token>/."""
    from kws_de.qc import scene_trigger_token

    _, _, _, _, _, scene = firmware_gen.prompt_sets()
    assert [d for d, _ in scene] == list(config.SCENE_TRIGGER_PROMPTS.values())
    for (display, slug), (token, want_display) in zip(
        scene, config.SCENE_TRIGGER_PROMPTS.items(), strict=True
    ):
        assert display == want_display
        assert slug == firmware_gen.slug(want_display)
        assert scene_trigger_token(display) == token


def test_sentence_prompts_say_prozent_for_light_levels():
    """Sentence prompts are spoken commands: light levels get the natural
    'Prozent' (a filler the grammar ignores), nothing else does; every valid
    intent in the catalog is present exactly once."""
    from kws_de.eval import build_catalog, intent_text

    sents = [intent_text(it) for it in build_catalog()]
    assert len(sents) == len(set(sents)) == 49
    levels = [s for s in sents if any(lv in s.split() for lv in config.LIGHT_LEVELS)]
    assert levels and all(s.endswith(" Prozent") for s in levels)
    assert not any("Prozent" in s for s in sents if s not in levels)
    assert "Licht Küche fünfzig Prozent" in sents
    assert "Heizung wärmer" in sents and "Aufstelldach auf" in sents
    # zones only ever attach to Licht (camper business logic)
    zoned_non_light = [
        s for s in sents if not s.startswith("Licht") and set(s.split()) & set(config.ZONES)
    ]
    assert not zoned_non_light


def test_c_tables_reproduce_librosa_mfcc():
    win, mel, dct = firmware_gen.mfcc_tables()
    rng = np.random.default_rng(0)
    x = rng.standard_normal(config.CLIP_SAMPLES).astype(np.float32) * 0.1
    ref = features.mfcc(x)
    got = firmware_gen.mfcc_reference(x, win, mel, dct)
    assert np.allclose(got, ref, atol=1e-3)


def test_mel_bands_reproduce_the_dense_filterbank_exactly():
    """The banded form drops only exact zeros, so the mel energies it produces
    must be bit-identical to the dense matmul, not merely close."""
    _, mel, _ = firmware_gen.mfcc_tables()
    start, length, weights = firmware_gen.mel_bands(mel)
    assert weights.size == int(length.sum())
    rebuilt = np.zeros_like(mel)
    off = 0
    for m in range(mel.shape[0]):
        rebuilt[m, start[m] : start[m] + length[m]] = weights[off : off + length[m]]
        off += length[m]
    assert np.array_equal(rebuilt, mel)


def test_generate_is_deterministic_and_complete(tmp_path):
    firmware_gen.generate(tmp_path)
    firmware_gen.generate(tmp_path / "again")
    for name in ("labels.h", "grammar.h", "prompts.h", "features_config.h", "test_vectors.h"):
        a = (tmp_path / name).read_text()
        assert a == (tmp_path / "again" / name).read_text()
    labels = (tmp_path / "labels.h").read_text()
    assert f"#define KWS_NUM_LABELS {len(config.COMMAND_LABELS)}" in labels
    assert f"#define KWS_SILENCE_INDEX {config.COMMAND_LABELS.index('_silence_')}" in labels
    assert f"#define KWS_UNKNOWN_INDEX {config.COMMAND_LABELS.index('_unknown_')}" in labels
    fc = (tmp_path / "features_config.h").read_text()
    assert "#define KWS_N_BINS 241" in fc
    assert "KWS_MEL_START[40]" in fc and "KWS_MEL_LEN[40]" in fc
    assert "#define KWS_MEL_NNZ 459" in fc and "KWS_MEL_W[459]" in fc
    tv = (tmp_path / "test_vectors.h").read_text()
    assert "TV_PCM[16000]" in tv and "TV_MFCC[49][10]" in tv


def test_check_passes_on_fresh_and_catches_changes(tmp_path):
    firmware_gen.generate(tmp_path)
    assert firmware_gen.check(tmp_path) == []

    # a real value change (>> the hardware-noise tolerance) is caught
    fc = tmp_path / "features_config.h"
    text = fc.read_text()
    m = next(re.finditer(r"-?\d+\.\d+e[+-]\d+f", text))
    fc.write_text(text[: m.start()] + f"{float(m.group()[:-1]) + 1.0:.5e}f" + text[m.end() :])
    assert "features_config.h" in firmware_gen.check(tmp_path)

    # a structural change (renamed macro) is caught even with identical floats
    firmware_gen.generate(tmp_path)
    labels = tmp_path / "labels.h"
    labels.write_text(labels.read_text().replace("KWS_NUM_LABELS", "KWS_LABEL_COUNT"))
    assert "labels.h" in firmware_gen.check(tmp_path)


def test_wake_int8_matches_microwakeword_requantisation():
    """int8 = (v*256 + 333)/666 - 128, clamped — the firmware's wakefront.c
    must agree exactly, so pin the formula's edges and a mid value here."""
    assert firmware_gen.wake_int8(0) == -128  # silence floors at INT8_MIN
    assert firmware_gen.wake_int8(333) == 0  # half the range lands mid-scale
    assert firmware_gen.wake_int8(666) == 127  # 26.0 in float terms saturates
    assert firmware_gen.wake_int8(65535) == 127  # and stays clamped well beyond it
    assert all(firmware_gen.wake_int8(v) <= firmware_gen.wake_int8(v + 1) for v in range(700))


def test_check_catches_an_embedded_model_that_does_not_match_its_stamp(tmp_path):
    """The two model headers are written together by kws-export --firmware but
    are two files; a half-regeneration leaves the device running a model the
    KWS_MODEL_ID beside it does not describe, and everything downstream --
    including the generated inference, built from model_data.h -- is then
    self-consistently wrong."""
    gen = pathlib.Path(__file__).resolve().parents[1] / "firmware" / "main" / "gen"
    firmware_gen.generate(tmp_path)
    for f in ("model_config.h", "model_data.h"):
        (tmp_path / f).write_text((gen / f).read_text())
    assert firmware_gen.check(tmp_path) == []
    # Flip one byte of the embedded model: same length, different hash.
    data = (tmp_path / "model_data.h").read_text()
    head, sep, rest = data.partition("{")
    first, comma, tail = rest.partition(",")
    (tmp_path / "model_data.h").write_text(f"{head}{sep}{int(first) ^ 1}{comma}{tail}")
    assert any("model_data.h" in name for name in firmware_gen.check(tmp_path))


def test_check_catches_a_wake_model_that_does_not_match_its_stamp(tmp_path):
    """The same guard over the wake pair (final-review S-2), which had none.
    It matters more here than for the command model: CI has no
    models/hey_bus.tflite to compare against, so KWS_WAKE_MODEL_ID is the only
    thing tying the committed wake bytes to the model they claim to be."""
    gen = pathlib.Path(__file__).resolve().parents[1] / "firmware" / "main" / "gen"
    firmware_gen.generate(tmp_path)
    for f in ("wake_model_config.h", "wake_model_data.h"):
        (tmp_path / f).write_text((gen / f).read_text())
    assert firmware_gen.check(tmp_path) == []
    data = (tmp_path / "wake_model_data.h").read_text()
    head, sep, rest = data.partition("{")
    first, comma, tail = rest.partition(",")
    (tmp_path / "wake_model_data.h").write_text(f"{head}{sep}{int(first) ^ 1}{comma}{tail}")
    assert any("wake_model_data.h" in name for name in firmware_gen.check(tmp_path))


def test_grammar_header_action_masks_decode_to_config():
    # The per-device action bitmask intent.c parses with must round-trip to
    # config.DEVICE_ACTIONS exactly -- it used to be hand-copied into intent.c,
    # where reordering ACTIONS silently corrupted it.
    h = firmware_gen.grammar_header()
    masks = [
        int(m, 16)
        for m in re.search(r"KWS_DEVICE_ACTIONS\[.*?\] = \{(.*?)\}", h)
        .group(1)
        .replace("u", "")
        .split(",")
    ]
    for dev, mask in zip(config.DEVICES, masks, strict=True):
        got = [a for i, a in enumerate(config.ACTIONS) if mask >> i & 1]
        assert got == [a for a in config.ACTIONS if a in config.DEVICE_ACTIONS[dev]], dev
    zoned = int(re.search(r"KWS_ZONED_DEVICE_MASK 0x([0-9a-f]+)u", h).group(1), 16)
    assert [d for i, d in enumerate(config.DEVICES) if zoned >> i & 1] == config.ZONED_DEVICES
