"""
pam_waveform.py
Μέρος Β: bits -> Gray -> M‑PAM -> κυματομορφή με τριγωνικούς παλμούς.

Χρήση:
  python pam_waveform.py --am IT2022078 --bits 110101100011100010010011 --Ns 32 --save waveform.png
  python pam_waveform.py --am IT2022078 --M 4 --random 2048 --Ns 32

Σημειώσεις:
- Rb = 1 Gbit/s (σταθερό).
- Αν δώσετε --M, υπερκαλύπτει την αντιστοίχιση από Α.Μ.
- Αν δώσετε --save σώζει εικόνα και δεν κάνει plt.show(), χρήσιμο σε headless.
"""
import argparse, numpy as np, matplotlib
import matplotlib.pyplot as plt
from helpers_common import (
    bits_to_groups, gray_map_to_levels, student_id_to_M,
    triangular_pulse_discrete, upsample_symbols
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--am", type=str, required=True, help="Αριθμός Μητρώου")
    ap.add_argument("--M", type=int, default=None, help="Υπέρβαση επιλογής M")
    ap.add_argument("--bits", type=str, default="", help="Bit string")
    ap.add_argument("--random", type=int, default=0, help="Τυχαία bits αν δεν δοθεί --bits")
    ap.add_argument("--Ns", type=int, default=32, help="Δείγματα ανά σύμβολο")
    ap.add_argument("--beta", type=float, default=1.0, help="β")
    ap.add_argument("--save", type=str, default="", help="Αρχείο PNG για αποθήκευση")
    args = ap.parse_args()

    last_digit = int(args.am[-1])
    M = args.M if args.M else student_id_to_M(last_digit)
    m = int(np.log2(M))

    bits = args.bits
    if not bits:
        nbits = args.random if args.random > 0 else 1024
        rng = np.random.default_rng(0)
        bits = ''.join(rng.choice(['0','1'], size=nbits))

    gmap = gray_map_to_levels(M, beta=args.beta)
    groups = bits_to_groups(bits, m)
    a = np.array([gmap[b] for b in groups], dtype=float)

    Rb = 1e9
    Rs = Rb / m
    Ts = 1.0 / Rs
    dt = Ts / args.Ns

    p = triangular_pulse_discrete(args.Ns)
    stem = upsample_symbols(a, args.Ns)
    s = np.convolve(stem, p, mode='full')
    t = np.arange(s.size) * dt

    plt.close('all')
    plt.figure()
    n1 = min((20+2) * args.Ns + len(p), s.size)
    plt.plot(t[:n1], s[:n1])
    plt.xlabel("t [s]"); plt.ylabel("s(t)")
    plt.title(f"PAM waveform, M={M}, m={m}, Ns={args.Ns}, Ts={Ts:.3e}s, AM={args.am}")
    plt.grid(True, which='both', axis='x', linestyle=':', linewidth=0.5)
    plt.tight_layout()

    if args.save or matplotlib.get_backend().lower().startswith("agg"):
        out = args.save if args.save else "waveform.png"
        plt.savefig(out, dpi=150)
        print(f"Saved plot to {out}")
    else:
        plt.show()

if __name__ == "__main__":
    main()
