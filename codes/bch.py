"""
All polynomials are stored as lists of coefficients starting from x^0.
So for example [2, 1, 3, 7] is 2 + x + 3x^2 + 7x^3.
"""

import numpy as np
from codes.code import Bits, CodeError, CorrectionCode, DecodeResult, as_bits

MIN_M, MAX_M = 2, 8

PRIMITIVE_POLYS = {
    2: [1, 1, 1],
    3: [1, 1, 0, 1],
    4: [1, 1, 0, 0, 1],
    5: [1, 0, 1, 0, 0, 1],
    6: [1, 1, 0, 0, 0, 0, 1],
    7: [1, 0, 0, 1, 0, 0, 0, 1],
    8: [1, 0, 1, 1, 1, 0, 0, 0, 1],
}


class BCHCode(CorrectionCode):
    """
    BCH code with length n = 2^m - 1 capable of correcting t errors.
    """

    def __init__(self, m: int, t: int):
        if not (MIN_M <= m <= MAX_M):
            raise CodeError(f"m must be in [{MIN_M}, {MAX_M}], got {m}")
        n = (1 << m) - 1
        if t < 1 or 2 * t >= n:
            raise CodeError(f"t must be in [1, {(n - 1) // 2}], got {t}")

        self.m = m
        self.t = t
        self.n = n
        p = sum((c << i) for i, c in enumerate(PRIMITIVE_POLYS[m]))

        exp = [0] * (2 * n)
        log = [0] * (n + 1)
        x = 1
        for i in range(n):
            exp[i] = x
            log[x] = i
            x *= 2
            if x & (1 << m):
                x ^= p  # reduction mod p
        for i in range(n, 2 * n):
            exp[i] = exp[i - n]
        self._exp = exp
        self._log = log

        generator = self._build_generator()
        r = len(generator) - 1
        k = n - r
        if k <= 0:
            raise CodeError(
                f"parameters (m={m}, t={t}) leave no space for message bits (r={r}, n={n}, n > r should hold)"
            )

        self.r = r
        self.k = k
        self.generator = generator

    def _gf_mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self._exp[self._log[a] + self._log[b]]

    def _gf_div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("attempt to divide by zero")
        if a == 0:
            return 0
        return self._exp[self._log[a] + self.n - self._log[b]]

    def _gf_poly_mul(self, p: list[int], q: list[int]) -> list[int]:
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if a == 0:
                continue
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= self._gf_mul(a, b)
        return out

    def _build_generator(self) -> list[int]:
        """Return coefficients of the code's generator polynomial."""
        g = [1]
        covered: set[int] = set()
        for i in range(1, 2 * self.t + 1):
            if i in covered:
                continue
            coset = []
            c = i
            while c not in covered:
                covered.add(c)
                coset.append(c)
                c = (c * 2) % self.n
            min_poly = [1]
            for exp_i in coset:
                min_poly = self._gf_poly_mul(min_poly, [self._exp[exp_i], 1])
            g = self._gf_poly_mul(g, min_poly)

        return g

    def syndromes(self, message: Bits) -> list[int]:
        """Compute syndromes S_i = Y(alpha^i) for i = 1..2t."""
        y = as_bits(message)
        if len(y) != self.n:
            raise CodeError(f"expected a codeword of length {self.n}, got {len(y)}")
        out = []
        for i in range(1, 2 * self.t + 1):
            acc = 0
            for pos, bit in enumerate(y):
                if bit:
                    acc ^= self._exp[(pos * i) % self.n]
            out.append(acc)
        return out

    def _gf_solve(self, A: list[list[int]], y: list[int]) -> list[int] | None:
        """Solve Ax = y over GF(2^m) using Gaussian elimination."""
        n = len(y)
        aug = [row[:] + [y[i]] for i, row in enumerate(A)]

        for col in range(n):
            pivot_row = next((r for r in range(col, n) if aug[r][col] != 0), None)
            if pivot_row is None:
                return None
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

            pivot = aug[col][col]
            if pivot != 1:
                for j in range(col, n + 1):
                    aug[col][j] = self._gf_div(aug[col][j], pivot)

            for r in range(n):
                if r == col or aug[r][col] == 0:
                    continue
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] ^= self._gf_mul(factor, aug[col][j])

        return [aug[i][n] for i in range(n)]

    def _pgz(self, s: list[int]) -> list[int] | None:
        """Return the error locator polynomial lambda(x) using Peterson-Gorenstein-Zierler method."""
        for v in range(self.t, 0, -1):
            matrix = [[s[r + c] for c in range(v)] for r in range(v)]
            rhs = [s[v + r] for r in range(v)]
            out = self._gf_solve(matrix, rhs)
            if out is not None:
                return [1] + out[::-1]
        return None

    def _chien_search(self, lam: list[int]) -> list[int] | None:
        """Find array indices of bit errors as roots of lambda(alpha^-pos) = 0."""
        deg = len(lam) - 1
        if deg < 1 or deg > self.t:
            return None

        positions = []
        for pos in range(self.n):
            inv_pos = (self.n - pos) % self.n
            val = lam[0]
            for j in range(1, deg + 1):
                coef = lam[j]
                if coef:
                    val ^= self._exp[self._log[coef] + (j * inv_pos) % self.n]
            if val == 0:
                positions.append(pos)

        if len(positions) != deg:
            return None
        return positions

    def encode_block(self, data: Bits) -> np.ndarray:
        m = as_bits(data)
        if len(m) != self.k:
            raise CodeError(f"expected {self.k} message bits, got {len(m)}")
        buf = [int(b) for b in m] + [0] * self.r
        g = self.generator
        for i in range(self.k):
            if buf[i]:
                for j, coef in enumerate(g):
                    buf[i + j] ^= coef
        return np.concatenate([m, np.array(buf[self.k :], dtype=np.uint8)])

    def decode_block(self, received: Bits) -> tuple[np.ndarray, DecodeResult]:
        y = as_bits(received)
        if len(y) != self.n:
            raise CodeError("attempt to decode a message with invalid length")

        s = self.syndromes(y)
        if not any(s):
            return y[: self.k].copy(), DecodeResult.SUCCESS

        lambda_ = self._pgz(s)  # `lambda` is a python keyword
        if lambda_ is None:
            return np.array([], dtype=np.uint8), DecodeResult.ERROR
        positions = self._chien_search(lambda_)
        if positions is None:
            return np.array([], dtype=np.uint8), DecodeResult.ERROR

        corrected = y.copy()
        for idx in positions:
            corrected[idx] ^= 1

        if any(self.syndromes(corrected)):
            return np.array([], dtype=np.uint8), DecodeResult.ERROR

        return corrected[: self.k], DecodeResult.REPAIRED

    def encode(self, data: Bits) -> np.ndarray:
        bits = as_bits(data)
        if len(bits) % self.k:
            raise CodeError(f"{len(bits)} bits is not a multiple of k={self.k}")
        if len(bits) == 0:
            return np.zeros(0, dtype=np.uint8)
        blocks = bits.reshape(-1, self.k)
        return np.concatenate([self.encode_block(b) for b in blocks])

    def decode(self, received: Bits) -> tuple[np.ndarray, list[DecodeResult]]:
        bits = as_bits(received)
        if len(bits) % self.n:
            raise CodeError(f"{len(bits)} bits is not a multiple of n={self.n}")
        out, results = [], []
        for block in bits.reshape(-1, self.n):
            data, res = self.decode_block(block)
            out.append(data)
            results.append(res)
        return (np.concatenate(out) if out else np.zeros(0, dtype=np.uint8)), results
