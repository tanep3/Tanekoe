"""Train and use a multistage LSF codebook with no access to evaluation audio."""

import ctypes as ct
from ctypes.util import find_library
from io import BytesIO
from math import gcd

import numpy as np
import pyworld
import soundfile as sf
from scipy.cluster.vq import kmeans2
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

from run_trajectory import lpc_to_lsf, repair_lsf, stage1

SEED = 20261207
BOOK_BITS = 8
STAGES = 5
FLEURS_TRAIN_SHA256 = "74c0f2455b71cac7a9aaa4474f93df1d773d545d9f9ef56fc21dc30a8c42ea52"

# Independent kana prompts covering voiced consonants, fricatives and vowels.
PROMPTS = (
    "あしたのあさ、あおいそらをみあげる。",
    "くもがながれて、やまのみちがあかるくなった。",
    "きのうかったきっぷを、つくえのうえにおいた。",
    "みずのながれるおとが、はしのしたからきこえる。",
    "ちいさなねこが、いすのうしろでねむっていた。",
    "よるになると、にわからすずむしのこえがする。",
    "みぎのたなには、あたらしいちずがならんでいる。",
    "でんしゃがえきにつくまえに、にもつをまとめた。",
    "まどをあけると、つめたいかぜがはいってきた。",
    "それぞれのはこに、しろいしるしをつけてください。",
    "ゆうびんきょくのまえで、ひさしぶりにともだちにあった。",
    "じゅうごふんごに、ぎんこうのよこでまちあわせる。",
    "ふるいしゃしんをみながら、ひっこしのひをおもいだした。",
    "まちのちゅうしんで、しょうぼうしゃのさいれんがなった。",
    "せっけんでてをあらい、あたたかいおちゃをいれた。",
    "おおきなつきが、びるのあいだからすこしずつのぼる。",
    "しおとこしょうをすこしくわえ、やさいをやわらかくにる。",
    "らいしゅうのげつようびに、しゅくだいをもっていく。",
    "えんぴつをけずったあとで、ゆっくりなまえをかいた。",
    "びじゅつかんで、あかとみどりのえをながめた。",
    "ひこうきのまどから、しろいゆきにおおわれたみねがみえた。",
    "ゆびさきにちからをいれて、ふたをまわした。",
    "きゃくせきのいちばんうしろで、がっきのおとをきいた。",
    "はやくはしっても、しんごうがかわるまではわたれない。",
)


def synthetic_audio():
    library = find_library("espeak-ng")
    if library is None:
        raise RuntimeError("Install libespeak-ng1 and espeak-ng-data or supply --fleurs-train.")
    api = ct.CDLL(library)
    audio_callback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_short), ct.c_int, ct.c_void_p)
    api.espeak_SetSynthCallback.argtypes = [audio_callback]
    api.espeak_SetVoiceByName.argtypes = [ct.c_char_p]
    api.espeak_SetParameter.argtypes = [ct.c_int, ct.c_int, ct.c_int]
    api.espeak_Synth.argtypes = [
        ct.c_char_p, ct.c_size_t, ct.c_uint, ct.c_int, ct.c_uint, ct.c_uint,
        ct.POINTER(ct.c_uint), ct.c_void_p,
    ]
    api.espeak_Info.restype = ct.c_char_p
    chunks = []

    @audio_callback
    def collect(samples, count, _events):
        if count:
            chunks.append(np.ctypeslib.as_array(samples, shape=(count,)).copy())
        return 0

    # AUDIO_OUTPUT_SYNCHRONOUS; sample rate is set by the installed voice.
    rate = api.espeak_Initialize(2, 0, None, 0)
    if rate <= 0:
        raise RuntimeError("eSpeak NG initialization failed")
    api.espeak_SetSynthCallback(collect)
    version = api.espeak_Info(None).decode()
    try:
        for voice, pitch, speed in ((b"ja", 36, 150), (b"ja+f2", 49, 165), (b"ja+m3", 62, 185)):
            if api.espeak_SetVoiceByName(voice) != 0:
                raise RuntimeError(f"eSpeak NG voice unavailable: {voice!r}")
            if api.espeak_SetParameter(1, speed, 0) or api.espeak_SetParameter(3, pitch, 0):
                raise RuntimeError("eSpeak NG rejected voice parameters")
            for prompt in PROMPTS:
                text = prompt.encode()
                chunks.clear()
                # POS_CHARACTER; espeakCHARS_UTF8 | espeakENDPAUSE.
                if api.espeak_Synth(text, len(text) + 1, 0, 1, 0, 0x1001, None, None):
                    raise RuntimeError("eSpeak NG synthesis failed")
                yield np.concatenate(chunks).astype(np.float64) / 32768, rate, version
    finally:
        api.espeak_Terminate()


def fleurs_audio(path, eval_ids):
    from pyarrow import parquet

    file = parquet.ParquetFile(path)
    ids = file.read(columns=["id"]).column("id").to_pylist()
    if set(ids) & eval_ids:
        raise ValueError("FLEURS sentence IDs overlap v1; use the official ja_jp train split.")
    if len(ids) < 96:
        raise ValueError("expected a full FLEURS ja_jp train shard")
    selected = set(np.random.default_rng(SEED).choice(len(ids), size=96, replace=False))
    offset = 0
    for batch in file.iter_batches(columns=["audio"], batch_size=16):
        for index in range(len(batch)):
            if offset + index in selected:
                encoded = batch.column(0)[index].as_py()["bytes"]
                audio, rate = sf.read(BytesIO(encoded))
                yield audio, rate, ""
        offset += len(batch)


def training_track(recording):
    samples, rate, version = recording
    if samples.ndim != 1:
        raise ValueError("expected single-channel training audio")
    factor = gcd(rate, stage1.FS)
    x = resample_poly(samples, stage1.FS // factor, rate // factor)
    f0, time = pyworld.dio(
        x, stage1.FS, f0_floor=stage1.WORLD_F0_FLOOR, f0_ceil=stage1.WORLD_F0_CEIL,
        frame_period=stage1.WORLD_HOP_MS,
    )
    f0 = pyworld.stonemask(x, f0, time, stage1.FS)
    envelope = pyworld.cheaptrick(x, f0, time, stage1.FS, f0_floor=stage1.WORLD_F0_FLOOR)
    energy = envelope.sum(axis=1)
    coefficients = stage1.lpc_coefficients(envelope)
    track = np.stack([lpc_to_lsf(frame) for frame in coefficients])
    active = energy >= energy.max() * 1e-5
    return (track[active][::2], uniform_filter1d(track, size=7, axis=0)[active][::3],
            len(samples) / rate, version)


def assignments(examples, book):
    norms = np.sum(book**2, axis=1)
    return np.concatenate([
        np.argmin(norms - 2 * (block @ book.T), axis=1)
        for block in np.array_split(examples, (len(examples) + 2047) // 2048)
    ])


def train_book(residual, rng):
    # Seed on a subset, then fit centroids on all training vectors using batched
    # matrix multiplication for nearest-neighbor assignment.
    sample = residual[rng.choice(len(residual), min(len(residual), 8192), replace=False)]
    book, _ = kmeans2(sample, 2**BOOK_BITS, iter=1, minit="++", rng=rng, missing="raise")
    for _ in range(16):
        labels = assignments(residual, book)
        counts = np.bincount(labels, minlength=len(book))
        occupied = counts != 0
        totals = np.zeros_like(book, dtype=np.float64)
        np.add.at(totals, labels, residual)
        book[occupied] = totals[occupied] / counts[occupied, None]
    return book


def train(path, eval_ids, map_tracks=map):
    rng = np.random.default_rng(SEED)
    recordings = synthetic_audio() if path is None else fleurs_audio(path, eval_ids)
    raw, smooth, durations, versions = zip(*map_tracks(training_track, recordings), strict=True)
    count, duration, version = len(raw), sum(durations), versions[0]
    raw, smooth = np.concatenate(raw), np.concatenate(smooth)
    # Smooth examples cover control points. A monotone frequency warp broadens
    # the training distribution without using recording-specific evaluation statistics.
    examples = np.concatenate([raw, smooth])
    warped = examples + rng.uniform(-0.48, 0.48, (len(examples), 1)) * np.sin(examples)
    examples = np.concatenate([examples, warped])
    examples = examples[rng.choice(len(examples), min(len(examples), 24000), replace=False)]
    residual = examples.astype(np.float32)
    books = []
    for stage in range(STAGES):
        book = train_book(residual, rng)
        books.append(book)
        residual -= book[assignments(residual, book)]
        print(f"Trained VQ stage {stage + 1}/{STAGES}", flush=True)
    source = f"eSpeak NG {version}（日本語 3 音色 × 24 文）" if path is None else "FLEURS ja_jp train"
    return np.stack(books), source, count, duration, len(examples)


def decode(indices, books):
    return repair_lsf(books[np.arange(indices.shape[1]), indices].sum(axis=1, dtype=np.float64))


def encode(values, books, weights, beam_width=6):
    n_keys, order = values.shape
    sums = np.zeros((n_keys, 1, order))
    paths = np.empty((n_keys, 1, 0), dtype=np.int64)
    rows = np.arange(n_keys)[:, None]
    for stage, book in enumerate(books):
        candidates = (sums[:, :, None, :] + book).reshape(n_keys, -1, order)
        compared = candidates
        if stage == len(books) - 1:
            compared = repair_lsf(candidates.reshape(-1, order)).reshape(candidates.shape)
        error = np.sum(weights[:, None, :] * (compared - values[:, None, :])**2, axis=2)
        best = np.argpartition(error, beam_width - 1, axis=1)[:, :beam_width]
        sums = candidates[rows, best]
        paths = np.concatenate((paths[rows, best // len(book)], (best % len(book))[..., None]), axis=2)
    winner = np.argmin(np.take_along_axis(error, best, axis=1), axis=1)
    return paths[np.arange(n_keys), winner]
