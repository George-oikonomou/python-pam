#!/usr/bin/env python3
"""
commands:
  python pam.py A --n 2 3 4
  python pam.py B --am 8 --Ns 32 --random 2048 --save waveform.png
  python pam.py C --am 8 --Ns 64 --save psd
"""

# CLI argument parsing
import argparse  # standard command-line interface parser
# Type hints for clarity; not required at runtime
from typing import List, Dict, Tuple, Optional

# Numerics and plotting
import numpy as np  # vectorized numerical computing
import matplotlib   # to query backend and save figures headlessly
import matplotlib.pyplot as plt  # plotting API

# ------------------------- Core helpers -------------------------

def am_to_M(am: str) -> int:
    """Even last digit -> M=4, odd -> M=8 (deterministic rule from AM)."""
    d = int(am.strip()[-1])              # take last digit of student ID
    return 4 if (d % 2 == 0) else 8      # parity decides 4-PAM or 8-PAM


def gray_recursive(n: int) -> List[str]:
    """Mirror-recursive construction of n-bit Gray code."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return ['']                      # base case: empty word
    prev = gray_recursive(n - 1)         # build Gray(n-1)
    # prefix '0' then '1' to reversed previous list to get Gray(n)
    return ['0' + c for c in prev] + ['1' + c for c in reversed(prev)]


def gray_iterative(n: int) -> List[str]:
    """Iterative n-bit Gray code using g = i ^ (i>>1)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    # format(..., f"0{n}b") ensures fixed n-bit strings with leading zeros
    return [format(i ^ (i >> 1), f"0{n}b") for i in range(1 << n)]


def bits_to_groups(bits: str, m: int) -> List[str]:
    """Split bitstring into m-bit words; right-pad zeros if length not multiple of m."""
    if any(ch not in "01" for ch in bits):
        raise ValueError("bits must contain only 0/1")
    pad = (-len(bits)) % m               # how many zeros to make len % m == 0
    if pad:
        bits = bits + '0' * pad          # right padding preserves earlier bits
    return [bits[i:i+m] for i in range(0, len(bits), m)]


def gray_map_to_levels(M: int, beta: float = 1.0) -> Dict[str, float]:
    """Map Gray labels to symmetric M-PAM amplitudes A_k=(2k−(M−1))·beta."""
    m = int(np.log2(M))                  # bits per symbol
    gray = gray_iterative(m)             # Gray label ordering
    k = np.arange(M)                     # indices 0..M-1
    levels = (2*k - (M - 1)) * beta      # centered levels: ..., -3,-1,+1,+3 for M=4
    return {gray[i]: float(levels[i]) for i in range(M)}


def triangular_pulse(Ns: int) -> np.ndarray:
    """Unit-peak discrete triangle with support n ∈ [-Ns, Ns]; Tp = Ts."""
    n = np.arange(-Ns, Ns+1)             # symmetric integer grid
    p = 1.0 - np.abs(n) / Ns             # linear decay to zero at ±Ns
    p[p < 0.0] = 0.0                     # numeric guard if Ns==0
    return p


def upsample_symbols(a: np.ndarray, Ns: int) -> np.ndarray:
    """Impulse train: place each symbol a[k] every Ns samples, zeros elsewhere."""
    x = np.zeros(len(a) * Ns)            # allocate zeros
    x[::Ns] = a                          # assign at indices 0, Ns, 2Ns, ...
    return x


def enforce_or_compute_Ts(m: int, Ts: Optional[float]) -> float:
    """Enforce bit rate Rb=1e9 b/s. If Ts missing, set Ts = m/Rb; else validate."""
    if Ts is None:
        return m / 1e9                   # exact Ts given m bits/symbol
    Rb_calc = m / Ts                     # implied bit rate from provided Ts
    if not np.isclose(Rb_calc, 1e9, rtol=1e-3):
        raise ValueError("Ts must satisfy Rb=1 Gbit/s: Ts = m / 1e9")
    return Ts


def triangle_Pf_analytic(f: np.ndarray, Tp: float) -> np.ndarray:
    """Triangle spectrum P(f) = Tp · sinc^2(f·Tp). NumPy's sinc uses π-normalization."""
    return Tp * np.sinc(f * Tp) ** 2

# ------------------------- Part A -------------------------

def PartA(n_list: List[int]) -> None:
    """Print Gray code for requested n values; cross-check recursive vs iterative."""
    use = n_list if n_list else [2, 3, 4]  # default demo orders
    for n in use:
        rec = gray_recursive(n)            # recursive construction
        it = gray_iterative(n)             # iterative construction
        if rec != it:
            print(f"[warn] recursive != iterative for n={n}") 
        print(f"n={n}: {it}")              # show  Gray list

# ------------------------- Part B -------------------------

def PartB(am: str,
          Ns: int = 32,
          Ts: Optional[float] = None,
          bits: Optional[str] = None,
          random_bits: int = 1024,
          beta: float = 1.0,
          save: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build PAM waveform s(t) by mapping bits → Gray(m) → M-PAM symbols → filter with triangle.
    Returns (t, s). Produces a plot and can save to file when headless.
    """
    M = am_to_M(am)                        # pick 4-PAM or 8-PAM from AM rule
    m = int(np.log2(M))                    # bits per symbol
    Ts_eff = enforce_or_compute_Ts(m, Ts)  # ensure Rb=1 Gbps
    dt = Ts_eff / Ns                       # sampling interval per symbol subdivision

    if bits is None:
        rng = np.random.default_rng(0)     # fixed seed for reproducibility
        bits = ''.join(rng.choice(['0', '1'], size=random_bits))  # random bitstring

    gmap = gray_map_to_levels(M, beta=beta)        # Gray label → amplitude
    groups = bits_to_groups(bits, m)               # chunk bits in m-sized words
    a = np.array([gmap[g] for g in groups], dtype=float)  # symbol sequence a[k]

    p = triangular_pulse(Ns)               # discrete pulse p[n]
    stem = upsample_symbols(a, Ns)         # impulses with spacing Ns samples
    s = np.convolve(stem, p, mode="full") # linear modulation: s = a * p
    t = np.arange(s.size) * dt             # time axis for plotting

    plt.close('all')                       # avoid leftover figures
    plt.figure()                           # create waveform figure
    n1 = min(s.size, (22 * Ns + len(p)))   # display ~20 symbols for readability
    plt.plot(t[:n1], s[:n1])               # plot initial window
    plt.xlabel("t [s]"); plt.ylabel("s(t)")
    plt.title(f"PAM waveform, M={M}, m={m}, Ns={Ns}, Ts={Ts_eff:.3e}s, AM={am}")
    plt.tight_layout()
    if save or matplotlib.get_backend().lower().startswith("agg"):
        out = save if save else "waveform.png"   # default filename when saving
        plt.savefig(out, dpi=150)
        print(f"Saved plot to {out}")           
    else:
        plt.show()                                # interactive display

    return t, s                                   # useful for unit tests

# ------------------------- Part C -------------------------

def PartC(am: str,
          Ns: int = 64,
          Ts: Optional[float] = None,
          beta: float = 1.0,
          pad_factor: int = 8,
          save: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare analytic triangle spectrum P(f) to FFT estimate; compute PAM PSD S_X(f).
    Returns (f, P_analytic, Sx).
    """
    M = am_to_M(am)                        # decide M from AM
    m = int(np.log2(M))                    # bits per symbol
    Ts_eff = enforce_or_compute_Ts(m, Ts)  # enforce Rb=1 Gbps
    dt = Ts_eff / Ns                       # sampling interval
    Tp = Ts_eff                            # triangle width equals symbol time

    # Build a centered, zero-padded triangle to get fine frequency grid in FFT
    p_dis = triangular_pulse(Ns)           # discrete triangle samples
    Npad = pad_factor * Ns                 # zero padding factor (time-domain)
    t = (np.arange(-Npad, Npad + 1) * dt)  # symmetric time vector
    pz = np.zeros(t.size)                  # preallocate zeros
    c = t.size // 2                        # center index
    off = len(p_dis) // 2                  # half-length of triangle
    pz[c - off:c - off + len(p_dis)] = p_dis  # place triangle at center

    # Compute centered FFT with correct dt scaling (Riemann sum approximation)
    X = dt * np.fft.fftshift(np.fft.fft(np.fft.fftshift(pz)))
    Ttot = t.size * dt                     # total observation time
    df = 1.0 / Ttot                        # frequency resolution
    f = (np.arange(-t.size // 2, t.size // 2) * df)  # centered frequency axis

    # Analytic triangle spectrum and PAM PSD with i.i.d. symbols
    P_an = triangle_Pf_analytic(f, Tp)     # P(f) = Tp·sinc^2(fTp)
    Ex2 = beta**2 * (M**2 - 1) / 3.0       # E[a^2] for symmetric M-PAM levels
    Sx = (Ex2 / Ts_eff) * (np.abs(P_an) ** 2)  # S_X(f) = (E[a^2]/Ts)|P(f)|^2

    plt.close('all')
    # Spectrum comparison: FFT (real part) versus analytic
    plt.figure(1)
    plt.plot(f, np.real(X), label="FFT: Re{P(f)}")
    plt.plot(f, P_an, label="Analytic Tp·sinc^2(f Tp)")
    plt.xlim([-10.0 / Tp, 10.0 / Tp])     # focus on main lobes and sidelobes
    plt.xlabel("f [Hz]"); plt.ylabel("P(f)"); plt.legend(); plt.tight_layout()

    # PSD plot S_X(f)
    plt.figure(2)
    plt.plot(f, Sx)
    plt.xlim([-5.0 / Ts_eff, 5.0 / Ts_eff])
    plt.xlabel("f [Hz]"); plt.ylabel("S_X(f)")
    plt.title(f"PSD, M={M}, β={beta}, Ts={Ts_eff:.3e}s, AM={am}")
    plt.tight_layout()

    if save or matplotlib.get_backend().lower().startswith("agg"):
        base = save if save else "psd"     # base filename when saving
        plt.figure(1); plt.savefig(f"{base}_Pf.png", dpi=150)
        plt.figure(2); plt.savefig(f"{base}_Sx.png", dpi=150)
        print(f"Saved plots to {base}_Pf.png and {base}_Sx.png")
    else:
        plt.show()

    return f, P_an, Sx

# ------------------------- CLI -------------------------

def _build_parser():
    """Minimal CLI. Only what's required so the three subcommands work."""
    p = argparse.ArgumentParser()         # top-level parser without descriptions
    sub = p.add_subparsers()              # enable subcommands A, B, C

    # A: Gray code printer
    pA = sub.add_parser("A")             # register subcommand "A"
    pA.add_argument("--n", type=int, nargs="*")  # optional list of n values
    pA.set_defaults(func=lambda a: PartA(a.n))     # bind handler for A

    # B: PAM waveform generator
    pB = sub.add_parser("B")             # register subcommand "B"
    pB.add_argument("--am", required=True)        # AM required to choose M
    pB.add_argument("--Ns", type=int)            # samples per symbol (optional)
    pB.add_argument("--Ts", type=float)          # symbol time (optional, validated)
    pB.add_argument("--bits", type=str)          # explicit bitstring (optional)
    pB.add_argument("--random", type=int)        # length for random bits if no --bits
    pB.add_argument("--beta", type=float)        # amplitude spacing β
    pB.add_argument("--save", type=str)          # filename for saving figure
    # set defaults inline to keep parser minimal (no help strings, no defaults here)
    pB.set_defaults(func=lambda a: PartB(
        a.am,
        a.Ns if a.Ns is not None else 32,              # default Ns=32
        a.Ts,
        a.bits,
        a.random if a.random is not None else (2048 if a.save and "waveform" in a.save else 1024),
        a.beta if a.beta is not None else 1.0,         # default β=1.0
        a.save
    ))

    # C: Spectrum and PSD
    pC = sub.add_parser("C")             # register subcommand "C"
    pC.add_argument("--am", required=True)        # AM required
    pC.add_argument("--Ns", type=int)            # samples per symbol (optional)
    pC.add_argument("--Ts", type=float)          # symbol time (optional)
    pC.add_argument("--beta", type=float)        # β spacing (optional)
    pC.add_argument("--pad", type=int)           # zero-padding factor for FFT window
    pC.add_argument("--save", type=str)          # base name for saved plots
    pC.set_defaults(func=lambda a: PartC(
        a.am,
        a.Ns if a.Ns is not None else 64,          # default Ns=64
        a.Ts,
        a.beta if a.beta is not None else 1.0,     # default β=1.0
        a.pad if a.pad is not None else 8,         # default pad_factor=8
        a.save
    ))
    return p


# Entry point

def main() -> None:
    """Parse CLI args and dispatch to the selected subcommand handler."""
    parser = _build_parser()              # build minimal parser
    args = parser.parse_args()            # parse command-line args into a namespace
    args.func(args)                       # call the function bound via set_defaults


if __name__ == "__main__":
    main()                               
