from abc import ABC, abstractmethod
import numpy as np
from enum import Enum
from typing import Union, List

Bits = Union[bytes, bytearray, List[int], np.ndarray]


class CodeError(ValueError):
    pass


def as_bits(data: Bits) -> np.ndarray:
    """Coerce bytes/list/ndarray to a validated 1-D uint8 array of 0/1."""
    if isinstance(data, (bytes, bytearray)):
        bits = np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))
    else:
        bits = np.asarray(data)
    if bits.ndim != 1:
        raise CodeError(f"expected a 1-D sequence of bits, got shape {bits.shape}")
    if bits.size and not np.isin(bits, (0, 1)).all():
        raise CodeError("data must contain only 0 and 1")
    return bits.astype(np.uint8)


def pad_to_multiple(bits: Bits, k: int) -> np.ndarray:
    b = as_bits(bits)
    rem = len(b) % k
    return b if rem == 0 else np.concatenate([b, np.zeros(k - rem, dtype=np.uint8)])


def is_power_of_two(n):
    return n > 0 and n.bit_count() == 1


class DecodeResult(Enum):
    SUCCESS = 0
    REPAIRED = 1
    ERROR = 2


class CorrectionCode(ABC):
    """Abstract base class for error-correction codes."""

    @abstractmethod
    def encode(self, data: Bits) -> np.ndarray:
        """Encodes the input data by adding error-correction bits/redundancy."""
        pass

    @abstractmethod
    def decode(self, received: Bits) -> tuple[np.ndarray, List[DecodeResult]]:
        """Decodes the received data, detecting and correcting any correctable errors."""
        pass
