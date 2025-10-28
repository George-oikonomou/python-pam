# helpers_common.py
"""
Κοινές συναρτήσεις για την εργασία PAM.

Κανόνας αντιστοίχισης Μ από Α.Μ. (σύμφωνα με την εκφώνηση):
- Αν το τελευταίο ψηφίο του Α.Μ. είναι άρτιο ⇒ M = 4.
- Αν το τελευταίο ψηφίο του Α.Μ. είναι περιττό ⇒ M = 8.

Αν χρειάζεται διαφορετικός κανόνας, αλλάζει στην student_id_to_M().
"""
import numpy as np
from typing import List, Tuple

def bits_to_groups(bits: str, m: int) -> List[str]:
    if any(ch not in "01" for ch in bits):
        raise ValueError("bits must contain only '0' and '1'")
    pad = (-len(bits)) % m
    if pad:
        bits = bits + '0' * pad
    return [bits[i:i+m] for i in range(0, len(bits), m)]

def gray_iterative(n: int) -> List[str]:
    return [format(i ^ (i >> 1), '0{}b'.format(n)) for i in range(1 << n)]

def constellation_levels(M: int, beta: float = 1.0) -> np.ndarray:
    k = np.arange(M)
    return (2*k - (M - 1)) * beta

def gray_map_to_levels(M: int, beta: float = 1.0) -> dict:
    m = int(np.log2(M))
    g = gray_iterative(m)
    A = constellation_levels(M, beta)
    return {g[i]: A[i] for i in range(M)}

def student_id_to_M(last_digit: int) -> int:
    # Εκφώνηση: άρτιο -> 4, περιττό -> 8
    return 4 if (last_digit % 2 == 0) else 8

def triangular_pulse_discrete(Ns: int) -> np.ndarray:
    n = np.arange(-Ns, Ns+1)
    p = 1.0 - np.abs(n) / Ns
    p[p < 0] = 0.0
    return p

def upsample_symbols(a: np.ndarray, Ns: int) -> np.ndarray:
    x = np.zeros(len(a) * Ns)
    x[::Ns] = a
    return x

def periodogram(x: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    N = x.size
    T = N * dt
    X = dt * np.fft.fftshift(np.fft.fft(np.fft.fftshift(x)))
    df = 1.0 / T
    f = (np.arange(-N/2, N/2) * df)
    S = (np.abs(X) ** 2) / T
    return S, f
