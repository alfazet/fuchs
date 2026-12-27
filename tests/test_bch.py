import itertools
import numpy as np
import pytest

from coder import CODECS, decode_from_image, encode_to_image
from codes.bch import BCHCode
from codes.code import CodeError, DecodeResult, as_bits, pad_to_multiple


def all_messages(k):
    return np.array(list(itertools.product([0, 1], repeat=k)), dtype=np.uint8)


def test_bch_15_7_parameters_and_generator():
    code = BCHCode(m=4, t=2)
    assert code.n == 15
    assert code.k == 7
    assert code.t == 2
    assert code.generator == [1, 0, 0, 0, 1, 0, 1, 1, 1]


def test_bch_15_7_minimum_distance_is_five():
    code = BCHCode(m=4, t=2)
    weights = [int(code.encode_block(m).sum()) for m in all_messages(code.k) if m.any()]
    assert min(weights) == 5


def test_all_messages_roundtrip_and_systematic():
    code = BCHCode(m=4, t=2)
    for m in all_messages(code.k):
        cw = code.encode_block(m)
        assert len(cw) == code.n
        assert np.array_equal(cw[: code.k], m)
        assert not any(code.syndromes(cw))
        decoded, res = code.decode_block(cw)
        assert res is DecodeResult.SUCCESS
        assert np.array_equal(decoded, m)


def test_every_single_error_is_repaired():
    code = BCHCode(m=4, t=2)
    for m in all_messages(code.k):
        cw = code.encode_block(m)
        for pos in range(code.n):
            damaged = cw.copy()
            damaged[pos] ^= 1
            decoded, res = code.decode_block(damaged)
            assert res is DecodeResult.REPAIRED, (m, pos)
            assert np.array_equal(decoded, m), (m, pos)


def test_every_double_error_is_repaired():
    code = BCHCode(m=4, t=2)
    for m in all_messages(code.k):
        cw = code.encode_block(m)
        for a, b in itertools.combinations(range(code.n), 2):
            damaged = cw.copy()
            damaged[a] ^= 1
            damaged[b] ^= 1
            decoded, res = code.decode_block(damaged)
            assert res is DecodeResult.REPAIRED, (m, a, b)
            assert np.array_equal(decoded, m), (m, a, b)


def test_triple_errors_detected_or_miscorrected():
    code = BCHCode(m=4, t=2)
    cw = code.encode_block(np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8))
    detected = 0
    for a, b, c in itertools.combinations(range(code.n), 3):
        damaged = cw.copy()
        damaged[[a, b, c]] ^= 1
        decoded, res = code.decode_block(damaged)
        assert res in (DecodeResult.ERROR, DecodeResult.REPAIRED)
        if res is DecodeResult.ERROR:
            assert len(decoded) == 0
            detected += 1
    assert detected > 0


def test_multiblock_roundtrip_with_two_errors_per_block():
    code = BCHCode(m=4, t=2)
    payload = as_bits(b"MAGAZYN-12")
    padded = pad_to_multiple(payload, code.k)
    cw = code.encode(padded)
    assert len(cw) % code.n == 0

    damaged = cw.copy()
    for block in range(len(cw) // code.n):
        base = block * code.n
        damaged[base + (block % code.n)] ^= 1
        damaged[base + ((block + 5) % code.n)] ^= 1

    decoded, results = code.decode(damaged)
    assert all(r is DecodeResult.REPAIRED for r in results)
    assert np.array_equal(decoded[: len(payload)], payload)
    assert bytes(np.packbits(decoded[: len(payload)])) == b"MAGAZYN-12"


@pytest.mark.parametrize("m,t,expected_n,expected_k", [(3, 1, 7, 4), (4, 3, 15, 5), (5, 2, 31, 21)])
def test_other_bch_parameters(m, t, expected_n, expected_k):
    code = BCHCode(m=m, t=t)
    assert (code.n, code.k) == (expected_n, expected_k)
    rng = np.random.default_rng(0)
    msg = rng.integers(0, 2, size=code.k, dtype=np.uint8)
    cw = code.encode_block(msg)
    for pos in itertools.combinations(range(code.n), t):
        damaged = cw.copy()
        damaged[list(pos)] ^= 1
        decoded, res = code.decode_block(damaged)
        assert res is DecodeResult.REPAIRED
        assert np.array_equal(decoded, msg)


def test_empty_and_invalid_inputs():
    code = BCHCode(m=4, t=2)
    assert len(code.encode(np.zeros(0, dtype=np.uint8))) == 0
    dec, res = code.decode(np.zeros(0, dtype=np.uint8))
    assert len(dec) == 0 and res == []

    with pytest.raises(CodeError):
        BCHCode(m=1, t=1)
    with pytest.raises(CodeError):
        BCHCode(m=4, t=0)
    with pytest.raises(CodeError):
        BCHCode(m=4, t=8)
    with pytest.raises(CodeError):
        code.encode(np.zeros(code.k - 1, dtype=np.uint8))
    with pytest.raises(CodeError):
        code.decode(np.zeros(code.n - 1, dtype=np.uint8))


def test_coder_bch_registration_and_image_roundtrip(tmp_path):
    assert "bch" in CODECS
    assert (CODECS["bch"].n, CODECS["bch"].k) == (15, 7)

    path = tmp_path / "bch.png"
    text = "koty korekcyjne"
    encode_to_image(text, path, w=15, codec="bch")
    decoded = decode_from_image(path, codec="bch")
    assert decoded.rstrip("\x00") == text