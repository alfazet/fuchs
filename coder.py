import math
import numpy as np

import codes.bch as bch
import codes.hamming as hm
import codes.nocode as nocode
from codes.code import DecodeResult
import image_io as iio


CODECS = {
    "hamming": hm.HammingCode(r=3),
    "bch": bch.BCHCode(m=4, t=2),
    "none": nocode.NoCode(),
}
DEFAULT_CODEC = "hamming"


def _str2bits(s: str) -> np.ndarray:
    return hm.as_bits(s.encode("utf-8"))


def _bits2str(bits: np.ndarray) -> str:
    arr = np.packbits(bits)
    s = arr.tobytes().decode("utf-8")
    return s


def _encode(bits: np.ndarray, codec: str) -> np.ndarray:
    codec = CODECS[codec]
    return codec.encode(hm.pad_to_multiple(bits, codec.k))


def _decode(bits: np.ndarray, codec: str):
    """Return (data, corrected, failed); the last two are masks over `bits`."""
    codec = CODECS[codec]
    bits = hm.as_bits(bits)
    corrected = np.zeros(len(bits), dtype=bool)
    failed = np.zeros(len(bits), dtype=bool)
    out = [np.zeros(0, dtype=np.uint8)]
    for start in range(0, len(bits) - codec.n + 1, codec.n):
        block = bits[start : start + codec.n]
        data, (result,) = codec.decode(block)
        # an uncorrectable block keeps its received data bits, so the text does not shift
        out.append(block[: codec.k] if result == DecodeResult.ERROR else data)
        if result == DecodeResult.REPAIRED:
            # codes are systematic: re-encoding the data gives the repaired block
            corrected[start : start + codec.n] = codec.encode(data) != block
        elif result == DecodeResult.ERROR:
            failed[start : start + codec.n] = True
    return np.concatenate(out), corrected, failed


def _rectangulate(bits: np.ndarray, w: int, l: int = -1) -> np.ndarray:
    # Compute length if not given (or invalid)
    if l < 1:
        l = int(math.ceil(len(bits) / w))

    if len(bits) > w * l:
        raise ValueError(
            "Too many bits to be encoded in rectangle with given dimensions."
        )

    if len(bits) < w * l:
        bits = np.concatenate([bits, np.zeros(w * l - len(bits))]).astype(np.uint8)

    rect = np.reshape(bits, (l, w))
    return rect


def _derectangulate(rect: np.ndarray) -> np.ndarray:
    return np.reshape(rect, (-1,))


def encode_to_image(s: str, path, w: int, l: int = -1, codec=DEFAULT_CODEC) -> None:
    bits = _str2bits(s)
    enc_bits = _encode(bits, codec)
    rect = _rectangulate(enc_bits, w, l)
    iio.write_bits(rect, path)


def decode_from_image(path, codec=DEFAULT_CODEC, details=False):
    base_rect = iio.read_bits(path)
    candidates = []
    for k in range(4):
        rect = np.rot90(base_rect, k=k)
        bits, corrected, failed = _decode(_derectangulate(rect), codec)
        raw = np.packbits(bits).tobytes()
        text = raw.decode("utf-8", errors="replace")
        if not details and not failed.any() and "\ufffd" not in text:
            return text
        # the encoder takes ASCII only: a wrong orientation gives many odd bytes
        odd = sum(not (32 <= x < 127 or x in (9, 10, 13)) for x in raw.rstrip(b"\0"))
        score = 8 * odd + int(failed.sum()) + int(corrected.sum())
        candidates.append((score, k, text, rect, corrected, failed))

    if not details:
        raise ValueError("Could not decode the code in any 90-degree orientation.")

    _, _, text, rect, corrected, failed = min(candidates, key=lambda c: c[:2])
    return text, {
        "bits": rect.tolist(),
        "corrected": np.argwhere(corrected.reshape(rect.shape)).tolist(),
        "failed": np.argwhere(failed.reshape(rect.shape)).tolist(),
    }
