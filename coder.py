import math
import numpy as np

import codes.bch as bch
import codes.hamming as hm
import codes.nocode as nocode
import image_io as iio


CODECS = {
    "hamming": hm.HammingCode(r=3),
    "bch": bch.BCHCode(m=4, t=2),
    "none": nocode.NoCode(),
}
DEFAULT_CODEC = "hamming"


def _str2bits(s: str) -> np.ndarray:
    enc = bytearray()
    enc.extend(map(ord, s))
    bits = hm.as_bits(enc)
    return bits


def _bits2str(bits: np.ndarray) -> str:
    arr = np.packbits(bits)
    s = arr.tobytes().decode("utf-8")
    return s


def _encode(bits: np.ndarray, codec: str) -> np.ndarray:
    codec = CODECS[codec]
    return codec.encode(hm.pad_to_multiple(bits, codec.k))


def _decode(bits: np.ndarray, codec: str) -> np.ndarray:
    codec = CODECS[codec]
    bits = hm.as_bits(bits)
    bits = bits[: (len(bits) // codec.n) * codec.n]
    data, _ = codec.decode(bits)
    return data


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


def decode_from_image(path, codec=DEFAULT_CODEC) -> str:
    last_err = None
    base_rect = iio.read_bits(path)
    for k in range(4):
        rect = np.rot90(base_rect, k=k)
        enc_bits = _derectangulate(rect)
        try:
            bits = _decode(enc_bits, codec)
            return _bits2str(bits)
        except ValueError as err:
            last_err = err

    raise ValueError(
        "Could not decode valid UTF-8 text in any 90-degree orientation."
    ) from last_err
