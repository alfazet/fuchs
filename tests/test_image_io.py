from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from image_io import BLOCK_SIZE, read_bits, write_bits

T = BLOCK_SIZE // 4  # grubość jednego pierścienia ramki (jak w write_bits)
HERE = Path(__file__).parent


def random_bits(h=20, w=30, seed=0):
    return np.random.default_rng(seed).integers(0, 2, size=(h, w), dtype=np.uint8)


def read_pixels(path):
    return np.asarray(Image.open(path).convert("L"))


# --- "zepsucia" obrazka, takie jak po zrobieniu zdjęcia aparatem -------------

def margin(g):
    return cv2.copyMakeBorder(g, 50, 80, 30, 120, cv2.BORDER_CONSTANT, value=255)


def scale(f):
    return lambda g: cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def rotate(angle):
    def f(g):
        g = margin(g)
        h, w = g.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        return cv2.warpAffine(g, m, (w, h), borderValue=255)
    return f


def perspective(g):
    g = margin(g)
    h, w = g.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[40, 20], [w - 10, 50], [w - 60, h - 10], [10, h - 40]])
    return cv2.warpPerspective(g, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=255)


def blur(g):
    return cv2.GaussianBlur(margin(g), (5, 5), 0)


def noise(g):
    rng = np.random.default_rng(0)
    g = margin(g) + rng.normal(0, 15, margin(g).shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def dim(g):  # słabo oświetlone zdjęcie: czerń i biel są szare
    return (margin(g) * 0.6 + 60).astype(np.uint8)


TRANSFORMS = {
    "margin": margin,
    "scale_0.25": scale(0.25),
    "scale_0.5": scale(0.5),
    "rotate_+5": rotate(5),
    "rotate_-10": rotate(-10),
    "perspective": perspective,
    "blur": blur,
    "noise": noise,
    "dim": dim,
}


class TestWriteBits:
    @pytest.mark.parametrize("h,w", [(2, 2), (10, 20), (30, 7)])
    def test_size_and_colors(self, tmp_path, h, w):
        path = tmp_path / "out.png"
        write_bits(random_bits(h, w), path)
        with Image.open(path) as img:
            assert img.format == "PNG"
            assert img.size == (w * BLOCK_SIZE + 4 * T, h * BLOCK_SIZE + 4 * T)
        assert set(np.unique(read_pixels(path)).tolist()) <= {0, 255}

    def test_frame(self, tmp_path):
        path = tmp_path / "out.png"
        n = 6
        write_bits(np.zeros((n, n), dtype=np.uint8), path)
        px = read_pixels(path)
        assert (px[:T] == 0).all() and (px[-T:] == 0).all()  # zewnętrzna czarna ramka
        assert (px[:, :T] == 0).all() and (px[:, -T:] == 0).all()
        # wewnętrzna ramka: na przemian biały, czarny, biały... (góra i lewy bok)
        for i in range(n):
            start = 2 * T + i * BLOCK_SIZE
            expected = 255 if i % 2 == 0 else 0
            assert (px[T:2 * T, start:start + BLOCK_SIZE] == expected).all()
            assert (px[start:start + BLOCK_SIZE, T:2 * T] == expected).all()

    def test_single_bit_maps_to_correct_block(self, tmp_path):
        path = tmp_path / "out.png"
        bits = np.zeros((10, 15), dtype=np.uint8)
        row, col = 3, 12
        bits[row, col] = 1
        write_bits(bits, path)
        data = read_pixels(path)[2 * T:-2 * T, 2 * T:-2 * T]  # sam środek, bez ramek
        black = data == 0
        assert black.sum() == BLOCK_SIZE * BLOCK_SIZE
        assert black[
            row * BLOCK_SIZE:(row + 1) * BLOCK_SIZE,
            col * BLOCK_SIZE:(col + 1) * BLOCK_SIZE,
        ].all()

    @pytest.mark.parametrize("shape", [(10,), (4, 4, 1)])
    def test_wrong_dimensions_raise(self, tmp_path, shape):
        with pytest.raises(ValueError):
            write_bits(np.zeros(shape, dtype=np.uint8), tmp_path / "out.png")

    @pytest.mark.parametrize("bad_value", [2, -1, 255])
    def test_non_binary_values_raise(self, tmp_path, bad_value):
        bits = np.zeros((5, 5), dtype=np.int64)
        bits[2, 2] = bad_value
        with pytest.raises(ValueError):
            write_bits(bits, tmp_path / "out.png")

    def test_invalid_input_does_not_create_file(self, tmp_path):
        path = tmp_path / "out.png"
        with pytest.raises(ValueError):
            write_bits(np.zeros(5), path)
        assert not path.exists()


class TestReadBits:
    def test_shape_and_datatype(self, tmp_path):
        bits = random_bits(12, 17)
        write_bits(bits, tmp_path / "a.png")
        result = read_bits(tmp_path / "a.png")
        assert result.shape == bits.shape
        assert result.dtype == np.uint8
        assert set(np.unique(result).tolist()) <= {0, 1}

    @pytest.mark.parametrize("h,w", [(2, 2), (5, 5), (10, 20), (30, 7), (3, 50), (64, 64)])
    @pytest.mark.parametrize("seed", range(3))
    def test_round_trip_any_size(self, tmp_path, h, w, seed):
        bits = random_bits(h, w, seed)
        write_bits(bits, tmp_path / "a.png")
        assert np.array_equal(read_bits(tmp_path / "a.png"), bits)

    @pytest.mark.parametrize("value", [0, 1])
    def test_uniform_bits(self, tmp_path, value):
        bits = np.full((10, 10), value, dtype=np.uint8)
        write_bits(bits, tmp_path / "a.png")
        assert np.array_equal(read_bits(tmp_path / "a.png"), bits)

    def test_accepts_str_path(self, tmp_path):
        bits = random_bits()
        path = str(tmp_path / "a.png")
        write_bits(bits, path)
        assert np.array_equal(read_bits(path), bits)


class TestPhotoLikeDistortions:
    @pytest.mark.parametrize("name", TRANSFORMS)
    @pytest.mark.parametrize("h,w", [(12, 20), (30, 30), (25, 8)])
    def test_bits_survive_distortion(self, tmp_path, name, h, w):
        bits = random_bits(h, w, seed=1)
        path = tmp_path / "a.png"
        write_bits(bits, path)
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(path), TRANSFORMS[name](img))
        assert np.array_equal(read_bits(path), bits)


class TestRealPhotos:
    # zdjęcia image1.jpg, image2.jpg... leżące obok tego pliku (brak zdjęć = test pominięty)
    @pytest.mark.parametrize("photo", sorted(HERE.glob("image*.jpg")), ids=lambda p: p.name)
    def test_photo_is_readable_and_consistent(self, tmp_path, photo):
        bits = read_bits(photo)
        assert bits.ndim == 2 and min(bits.shape) >= 2
        assert bits.dtype == np.uint8
        assert set(np.unique(bits).tolist()) <= {0, 1}
        # zapisz odczytane bity i odczytaj jeszcze raz -> musi wyjść to samo
        write_bits(bits, tmp_path / "again.png")
        assert np.array_equal(read_bits(tmp_path / "again.png"), bits)


class TestErrors:
    def test_all_white_image_raises(self, tmp_path):
        path = tmp_path / "in.png"
        cv2.imwrite(str(path), np.full((200, 200), 255, dtype=np.uint8))
        with pytest.raises(ValueError):
            read_bits(path)

    def test_missing_file_raises(self, tmp_path):
        # biblioteka nie sprawdza istnienia pliku, więc leci błąd z OpenCV
        # (gdyby kiedyś dodać sprawdzenie, FileNotFoundError też przejdzie)
        with pytest.raises((FileNotFoundError, cv2.error)):
            read_bits(tmp_path / "does_not_exist.png")
