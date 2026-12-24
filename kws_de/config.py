import functools
import os
import sys
import tomllib
from pathlib import Path

SAMPLE_RATE = 16000
CLIP_MS = 1000
CLIP_SAMPLES = SAMPLE_RATE * CLIP_MS // 1000  # 16000
WIN_SAMPLES = 480  # 30 ms
HOP_SAMPLES = 320  # 20 ms
N_MELS = 40
N_MFCC = 10
N_FRAMES = (CLIP_SAMPLES - WIN_SAMPLES) // HOP_SAMPLES + 1  # 49

COMMANDS = ["Licht", "Kühlschrank", "Camping", "Heizung", "Wasser"]
LABELS = COMMANDS + ["_unknown_", "_silence_"]
NUM_CLASSES = len(LABELS)  # 7

# Training mini-batch. 128 (not 32) since E9: the nets are tiny (tens of k params on
# 49x10 MFCC), so per-step overhead dominated; 4x fewer steps, same Adam defaults.
BATCH_SIZE = 128

# On-device resource budgets (see spec Global Constraints).
MAX_MODEL_BYTES = 500_000
MAX_ARENA_BYTES = 300_000
# Raised from 3.0 M in E16: the width-48 command model spends 4,234,704 MACs, and the
# binding constraint is the 100 ms recognise step it has to fit in, not this figure.
MAX_MACS = 5_000_000
MAX_LATENCY_MS = 30

_REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Storage resolver (design §1) -------------------------------------------
# data/ and models/ are gitignored; their physical home is a per-machine detail.
# Each location resolves in this order: explicit env var → per-machine config
# file → per-OS default. A default is always COMPUTED (never a committed machine
# path), so a fresh clone works with no configuration and no hardcoded volume.
#
#   data root : KWS_DATA_ROOT → config.toml [data_root] → repo root (macOS) /
#               ~/kws-data (Linux)
#   noise dir : KWS_NOISE_DIR → config.toml [noise_dir] → None (van aug off)
#   rir dir   : KWS_RIR_DIR   → config.toml [rir_dir]   → None (van aug off)
#
# The config file lives at ${XDG_CONFIG_HOME:-~/.config}/kws-de/config.toml and
# is never committed. Setting KWS_DATA_ROOT reproduces exactly the previous
# behaviour (one shared <root>/data + <root>/models for every worktree). Run
# `kws-doctor` to print what actually resolved.


def _config_file_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return Path(base) / "kws-de" / "config.toml"


@functools.lru_cache(maxsize=1)
def _config_file() -> dict:
    """Parse the per-machine config.toml once. Missing/unreadable/malformed file
    resolves to {} — configuration is optional, never fatal. The env var is read
    live (not cached) so tests and shells can override without a cache reset."""
    path = _config_file_path()
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
    except (FileNotFoundError, IsADirectoryError, PermissionError, tomllib.TOMLDecodeError):
        return {}


def _default_data_root() -> Path:
    # macOS keeps the historical repo-root default (an external SSD is opted into
    # via env/config, never hardcoded here); Linux defaults to ~/kws-data.
    if sys.platform.startswith("linux"):
        return Path.home() / "kws-data"
    return _REPO_ROOT


def _resolve_dir(env_var: str, file_key: str, default: Path | None) -> Path | None:
    val = os.environ.get(env_var)
    if val:
        return Path(val)
    file_val = _config_file().get(file_key)
    if file_val:
        return Path(str(file_val))
    return default


def _resolve_data_root() -> Path:
    root = _resolve_dir("KWS_DATA_ROOT", "data_root", _default_data_root())
    assert root is not None  # data_root always has a computed default
    return root


def noise_dir() -> Path | None:
    """Resolved van-augmentation noise directory, or None when unconfigured
    (van augmentation stays off). Read dynamically so env changes take effect."""
    return _resolve_dir("KWS_NOISE_DIR", "noise_dir", None)


def rir_dir() -> Path | None:
    """Resolved van-augmentation room-impulse-response directory, or None when
    unconfigured. Read dynamically so env changes take effect."""
    return _resolve_dir("KWS_RIR_DIR", "rir_dir", None)


_DATA_ROOT = _resolve_data_root()
DATA_DIR = _DATA_ROOT / "data"
MODELS_DIR = _DATA_ROOT / "models"


def label_index(label: str) -> int:
    return LABELS.index(label)


# --- v2: wake word + slot commands (additive; v1 constants above untouched) ---
WAKE_WORD = "Hey Bus"
# Guided-recorder "Hey Bus"-only session: this many single-take reads, no
# doubled reads like the word/sentence/negative sets (real wake positives,
# not review pairs).
WAKE_PROMPT_REPEATS = 5
# Guided-recorder "Licht" session (#136): the light-only firmware's two
# commands (#133) read whole, wake word included, LIGHT_TAKES takes each — the
# positives for enrollment (E71) and the device test. (display, expected
# intent): the take is QC'd like a Situationen answer (session.csv set
# "elicit"), so the wake phrase is cut into approved/wake/ and the command
# filed as a phrase.
LIGHT_PROMPTS: list[tuple[str, str]] = [
    ("Hey Bus, Licht an", "Licht an"),
    ("Hey Bus, Licht aus", "Licht aus"),
]
LIGHT_TAKES = 10
WAKE_LABELS = ["wake", "_not_"]
DEVICES = ["Licht", "Kühlschrank", "Heizung", "Aufstelldach"]
ZONES = ["Küche", "Dach", "Außen", "Lesen"]  # light zones — apply to Licht only
# Light brightness levels (Licht only). Spoken German number words (single tokens for KWS);
# map to the app's 0-10 brightness scale: fünfundzwanzig≈3, fünfzig=5, fünfundsiebzig≈8, hundert=10.
LIGHT_LEVELS = ["fünfundzwanzig", "fünfzig", "fünfundsiebzig", "hundert"]
ACTIONS = [
    "an",
    "aus",
    "auf",
    "zu",
    "heller",
    "dunkler",
    "wärmer",
    "kälter",
    "leise",
    *LIGHT_LEVELS,
]
# Fused Licht+zone compounds a speaker naturally says instead of "Licht <zone>"
# (e.g. "Küchenlicht an" for "Licht Küche an"). Maps compound word -> the zone
# it stands for; kws_de.grammar.parse()/firmware/main/intent.c treat the
# compound as device=Licht + this zone in one token (see both for the wiring).
#
# NOT added to COMMAND_LABELS/LABELS: the trained command model only has
# KWS_MODEL_NUM_CLASSES=23 outputs (firmware/main/gen/model_config.h), and
# recognise.cc asserts KWS_NUM_LABELS == KWS_MODEL_NUM_CLASSES at compile time.
# Growing COMMAND_LABELS here without retraining would desync kws-fwgen's
# generated gen/labels.h from that model and break the firmware build. These
# compounds are grammar-ready but unrecognizable by the device until the next
# retrain adds them as their own classes (see docs/paper-notes.md E50).
#
# "Dach" (the roof-hatch light) is excluded: unlike Küche/Außen/Lesen, German
# speakers don't have a one-word compound for it -- "Dachlicht" never occurs
# in SITUATIONS' natural scene text below (grep confirms), where Küchenlicht/
# Außenlicht/Leselicht already do; the roof light is just "das Licht".
LIGHT_COMPOUNDS = {"Küchenlicht": "Küche", "Außenlicht": "Außen", "Leselicht": "Lesen"}
# Guided/elicit prompts for the above -- an/aus only, the idiom's natural
# form ("Küchenlicht heller" is not how this gets said; brightness stays
# "Licht Küche heller"). Same status as LIGHT_COMPOUNDS: not yet wired into
# prompt_sets()/SITUATIONS (kws_de.qc.vocab()/label_for_token only know
# DEVICES+ZONES+ACTIONS, so they cannot segment or label a token that isn't
# one of those -- wiring this in now would silently break word-cutting/QC for
# every take that reads it). Wire in at the retrain that adds LIGHT_COMPOUNDS
# to COMMAND_LABELS, the same way heller/dunkler etc. are single word classes.
LIGHT_COMPOUND_PROMPTS = [
    f"{word} {action}" for word in LIGHT_COMPOUNDS for action in ("an", "aus")
]

# Scene triggers: a single spoken phrase that maps to a COMPLETE Intent by itself
# (device+zone+action all at once), unlike LIGHT_COMPOUNDS which still needs a
# following action word. Same pending status as LIGHT_COMPOUNDS/E50: NOT in
# COMMAND_LABELS/LABELS -- see that dict's comment for the exact
# KWS_NUM_LABELS == KWS_MODEL_NUM_CLASSES coupling this would break. Grammar-ready
# (kws_de.grammar.parse()/firmware/main/intent.c both treat a SCENE_TRIGGERS token
# as short-circuiting straight to its mapped Intent), unreachable from a live
# recognition until a retrain adds these as their own classes.
#
# Keys are the TOKEN a trained class would emit -- a single string with no
# internal space, since grammar.py's event list and intent.c's
# space-delimited `strtok` both assume one token per word/class. "Leseratte" is
# already one German word, but "Gute Nacht"/"Guten Morgen" are two, so their
# token joins the words the same way a real fused compound would
# ("Küchenlicht" has no space either); SCENE_TRIGGER_PROMPTS below keeps the
# natural two-word spelling for TTS/display. Values are (device, zone, action).
#
# Length check (CLIP_MS=1000, a 1s window): "Guten Morgen" is 4 syllables,
# comparable to existing single-word classes like "Aufstelldach" (3) or
# "Außenlicht" (3) that already fit; "Gute Nacht" (3 syllables) and
# "Leseratte" (4 syllables) fit the same way. The one real risk a true fused
# compound doesn't have: these two are separately-written words a speaker may
# pause between, so a slow/enunciated take could run longer than a genuine
# compound's single unbroken word -- worth confirming against real recordings
# once a guided session captures them, not assumed safe from syllable count
# alone.
# "Nachtlicht" -> fünfundzwanzig (25%, the LOWEST existing LIGHT_LEVELS word):
# there is no dimmer level word today, so 25% is the closest existing match to
# "a bit of light for the night", not a considered design choice -- flag for
# the coordinator in case a genuinely lower level word should be added instead
# of reusing 25%.
SCENE_TRIGGERS: dict[str, tuple[str, str | None, str]] = {
    "GuteNacht": ("Licht", None, "aus"),
    "GutenMorgen": ("Licht", None, "an"),
    "Leseratte": ("Licht", "Lesen", "an"),
    "Nachtlicht": ("Licht", None, "fünfundzwanzig"),
}
# Natural-language spelling per trigger token, for TTS synthesis/guided-recording
# display only -- never fed to parse()/intent_parse() (those only ever see the
# SCENE_TRIGGERS token). Same not-yet-wired-into-prompt_sets() status as
# LIGHT_COMPOUND_PROMPTS and for the identical reason (kws_de.qc.vocab()/
# label_for_token() only know DEVICES+ZONES+ACTIONS).
SCENE_TRIGGER_PROMPTS: dict[str, str] = {
    "GuteNacht": "Gute Nacht",
    "GutenMorgen": "Guten Morgen",
    "Leseratte": "Leseratte",
    "Nachtlicht": "Nachtlicht",
}
ZONED_DEVICES = ["Licht"]
# Per-device allowed actions — grounded in the real controllable functions.
DEVICE_ACTIONS = {
    "Licht": ["an", "aus", "heller", "dunkler", *LIGHT_LEVELS],
    "Kühlschrank": ["an", "aus", "leise"],
    "Heizung": ["an", "aus", "wärmer", "kälter"],
    "Aufstelldach": ["auf", "zu"],
}
COMMAND_LABELS = DEVICES + ZONES + ACTIONS + ["_unknown_", "_silence_"]


def command_index(label: str) -> int:
    return COMMAND_LABELS.index(label)


# Guided-recorder "Situationen" (elicitation) prompts: a scene or a question the
# device asks, paired with the EXPECTED INTENT it is meant to elicit — not the
# words to read. The speaker answers in their own phrasing, wake word included
# ("Hey Bus, mach das Licht in der Küche an"), so this collects natural command
# speech instead of read sentences (E30: read speech scored 0.27 on natural
# field clips). Weighted to real commands across DEVICES/ZONES/ACTIONS, plus a
# few question forms; deliberately no number-word drills (a scene that just
# asks for a number teaches nothing about natural phrasing).
SITUATIONS: list[tuple[str, str]] = [
    ("Es ist dunkel in der Küche.", "Licht Küche an"),
    ("Ihr geht schlafen, das Küchenlicht brennt noch.", "Licht Küche aus"),
    ("Draußen ist es stockfinster und ihr wollt raus.", "Licht Außen an"),
    ("Ihr seid wieder drin, das Außenlicht kann aus.", "Licht Außen aus"),
    ("Zum Lesen ist es zu dunkel.", "Licht Lesen an"),
    ("Du bist fertig mit Lesen und willst das Leselicht aus.", "Licht Lesen aus"),
    ("Wo soll das Licht angehen?", "Licht Dach an"),
    ("Wo soll das Licht ausgehen?", "Licht Dach aus"),
    ("Das Leselicht blendet dich beim Lesen.", "Licht Lesen dunkler"),
    ("Die Küche ist zu düster zum Kochen.", "Licht Küche heller"),
    ("Ein sanftes Licht zum Einschlafen in der Küche.", "Licht Küche fünfundzwanzig"),
    ("Du willst die Küche auf volle Helligkeit.", "Licht Küche hundert"),
    ("Wie hell soll das Licht in der Küche sein?", "Licht Küche fünfzig"),
    ("Wo soll die Heizung an?", "Heizung an"),
    ("Dir ist kalt im Bus.", "Heizung an"),
    ("Es ist drinnen zu warm geworden.", "Heizung aus"),
    ("Die Heizung läuft, aber dir ist immer noch kalt.", "Heizung wärmer"),
    ("Es wird euch langsam zu warm.", "Heizung kälter"),
    ("Was soll mit der Heizung passieren?", "Heizung aus"),
    ("Ihr kommt am Stellplatz an und wollt kühlen.", "Kühlschrank an"),
    ("Ihr packt ab und der Kühlschrank kann aus.", "Kühlschrank aus"),
    ("Der Kühlschrank brummt euch nachts wach.", "Kühlschrank leise"),
    ("Was soll mit dem Kühlschrank passieren?", "Kühlschrank an"),
    ("Ihr wollt das Dach für die Nacht öffnen.", "Aufstelldach auf"),
    ("Ihr fahrt los, das Dach muss zu.", "Aufstelldach zu"),
    ("Was soll mit dem Dach passieren?", "Aufstelldach auf"),
    ("Ihr kommt spät abends am Stellplatz an, es ist dunkel draußen.", "Licht Außen an"),
    ("Beim Kochen wird es dir zu warm in der Küche.", "Heizung kälter"),
    ("Das Leselicht ist dir zu schwach zum Lesen.", "Licht Lesen heller"),
    ("Wo soll es heller werden?", "Licht Dach heller"),
]

# Guided-recorder "negative" prompts: everyday German sentences that contain
# none of the command vocabulary. Used only for on-device recording; the
# recordings feed false-accept evaluation later.
NEGATIVE_PROMPTS = [
    "wie spät ist es",
    "wo sind wir gerade",
    "hast du den Schlüssel gesehen",
    "morgen wird es regnen",
    "ich habe Hunger",
    "wann fahren wir los",
    "das war ein schöner Tag",
    "kannst du mir helfen",
    "der Kaffee ist fertig",
    "wir brauchen noch Brot",
    "ich gehe kurz raus",
    "mach die Musik leiser",
    "wie weit ist es noch",
    "das Wetter ist super",
    "ich bin müde",
    "hast du gut geschlafen",
    "wir sind gleich da",
    "gib mir bitte das Handtuch",
    "die Kinder schlafen schon",
    "was gibt es heute zum Essen",
    # Near-miss negatives for the pending SCENE_TRIGGERS words (kws_de.config):
    # "Nacht"/"Morgen" used as ordinary greetings/farewells, and reading in an
    # everyday (non-command) context -- NOT the trigger phrases themselves.
    # "Sie ist eine richtige Leseratte" (a compliment using the literal
    # trigger word) was deliberately left out: unlike the two-word triggers,
    # "Leseratte" is one unbroken word, so a `negative_windows()` 1s hop
    # window could isolate it whole, giving the eventual positive class a
    # contradictory `_unknown_`-labelled duplicate of itself -- the exact
    # contamination `test_negative_prompts_contain_no_command_words` already
    # guards against for DEVICES/ZONES/ACTIONS. The two-word triggers below
    # keep this residual risk (a hop window could still catch "gute nacht"
    # whole) but are kept anyway: greeting formulas are common, valuable
    # negative material, and their internal word boundary/sentence prosody
    # make an exact-length isolation less likely than for a single word.
    "gute Nacht bis morgen",
    "der Morgen war kalt und neblig",
    "ich habe die ganze Nacht gelesen",
    # Nachtlicht (compound noun): dark/night theme without the literal
    # trigger word and without "Licht" -- "Licht" is already forbidden in
    # every negative (see test_negative_prompts_contain_no_command_words,
    # it's a live DEVICES word), so an actual "Nacht ... Licht said
    # separately" near-miss cannot be built without tripping that guard.
    "das Zimmer war nachts stockdunkel",
]
# Guided-recorder "Alltag" session (#141): real `_unknown_` material that says
# something other than NEGATIVE_PROMPTS, one take each. The first half carries
# words that sound like commands (nicht, Fach, Haus, schneller, Zeitung). Takes
# are written as set "negatives", so QC files them like the other negatives.
EVERYDAY_PROMPTS = [
    "das weiß ich leider nicht",
    "heute kommt niemand mehr vorbei",
    "ihr Gesicht war ganz rot",
    "das Gewicht stimmt nicht",
    "der Bach führt viel Wasser",
    "wir treffen uns um acht",
    "das Buch liegt im oberen Fach",
    "der Hund schläft vor dem Haus",
    "eine Maus lief über den Weg",
    "draußen ist es windig",
    "wir kaufen morgen frische Brötchen",
    "ich laufe gern am Strand",
    "der Wein liegt im Keller",
    "der Teller ist noch schmutzig",
    "wir müssen schneller gehen",
    "er liest jeden Tag die Zeitung",
    "die Leitung ist besetzt",
    "unsere Reise dauert drei Wochen",
    "die Wiese ist noch nass",
    "das ist schon lange her gewesen",
    "der Besen steht hinter der Tür",
    "mein Onkel wohnt in Bremen",
    "deine Ärmel sind viel länger",
    "meine Schwester ist älter als ich",
    "die Kirche ist gleich nebenan",
    "möchtest du ein Stück Kuchen",
    "die Kuh steht mitten im Weg",
    "mein linker Schuh drückt",
    "die Bahn hat wieder Verspätung",
    "der Mann trägt einen Hut",
    "es ist kurz nach fünf",
    "das kostet zwanzig Euro",
    "am Campingplatz bellen die Hunde",
    "kennst du den Weg nach Hamburg",
    "wir haben den Bus verpasst",
    "der Bus fährt um neun",
    "hier riecht es nach Kaffee",
    "wo ist meine Brille",
    "ich rufe dich später zurück",
    "hast du die Fahrräder gesehen",
    "der Tank ist fast leer",
    "wir brauchen neues Gas",
    "das Wasser kocht gleich",
    "die Milch ist sauer geworden",
    "kannst du kurz die Tür halten",
    "ich suche mein Handy",
    "wir bleiben noch eine Nacht",
    "morgen fahren wir weiter",
    "der Parkplatz ist leider voll",
    "was kostet die Fähre",
    "gibt es hier eine Dusche",
    "das Essen schmeckt richtig gut",
    "ich mag keine Tomaten",
    "bitte sei vorsichtig",
    "das habe ich ganz vergessen",
    "der Film war ziemlich langweilig",
    "wer hat gestern gewonnen",
    "sie arbeitet in einer Schule",
    "ich brauche eine Pause",
    "danke für deine Hilfe",
]
