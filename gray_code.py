"""
gray_code.py
Python 3.x. No third‑party modules required.

Part A: Recursive and iterative Gray code generators for order n.
Also prints results for n=2, 3, 4.
"""

from typing import List

def gray_recursive(n: int) -> List[str]:
    """
    Return Gray code of order n using classic mirror recursion.
    Example:
        n=2 -> ['00','01','11','10']
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return ['']
    prev = gray_recursive(n - 1)
    left = ['0' + code for code in prev]
    right = ['1' + code for code in reversed(prev)]
    return left + right

def gray_iterative(n: int) -> List[str]:
    """
    Return Gray code of order n using the binary-to-Gray mapping:
        gray(i) = i ^ (i >> 1)  for i in [0..2^n-1].
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    out = []
    for i in range(1 << n):
        g = i ^ (i >> 1)
        out.append(format(g, '0{}b'.format(n)))
    return out

def _demo():
    for n in (2, 3, 4):
        r = gray_recursive(n)
        it = gray_iterative(n)
        assert r == it, f"Mismatch at n={n}"
        print(f"n={n} Gray code: {r}")

if __name__ == "__main__":
    _demo()
