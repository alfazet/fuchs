import pytest

from coder import CODECS, decode_from_image, encode_to_image


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("text", ["abc", "é", "zażółć gęślą jaźń", "日本語 🦊"])
def test_utf8_roundtrip(tmp_path, codec, text):
    path = tmp_path / "code.png"
    encode_to_image(text, path, 7, codec=codec)
    assert decode_from_image(path, codec=codec).rstrip("\x00") == text
