from codes.code import *

class NoCode(CorrectionCode):
    n = k = 1

    def encode(self, data) -> np.ndarray:
        return as_bits(data)

    def decode(self, received) -> tuple[np.ndarray, list]:
        bits = as_bits(received)
        return bits, [DecodeResult.SUCCESS] * len(bits)


