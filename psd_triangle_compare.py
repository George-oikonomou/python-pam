"""
psd_triangle_compare.py
Μέρος Γ: Αναλυτικό P(f) τριγώνου και PSD PAM. Σύγκριση με FFT.

Χρήση:
  python psd_triangle_compare.py --am IT2022078 --Ns 64 --save psd.png
"""
import argparse, numpy as np, matplotlib
import matplotlib.pyplot as plt
from helpers_common import triangular_pulse_discrete, periodogram, student_id_to_M

def P_tri_analytical(f, Tp):
    # P(f) = Tp * sinc(f Tp)^2  με sinc(x)=sin(pi x)/(pi x)
    return Tp * np.sinc(f * Tp)**2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", type=int, default=64, help="Δείγματα ανά σύμβολο")
    ap.add_argument("--beta", type=float, default=1.0, help="β")
    ap.add_argument("--am", type=str, required=True, help="ΑΜ")
    ap.add_argument("--M", type=int, default=None, help="Υπέρβαση επιλογής M")
    ap.add_argument("--save", type=str, default="", help="Αρχείο PNG για αποθήκευση")
    args = ap.parse_args()

    last_digit = int(args.am[-1])
    M = args.M if args.M else student_id_to_M(last_digit)
    m = int(np.log2(M))

    Rb = 1e9
    Rs = Rb / m
    Ts = 1.0 / Rs
    dt = Ts / args.Ns
    Tp = Ts

    # Centered discrete triangle for FFT comparison
    p_dis = triangular_pulse_discrete(args.Ns)
    Npad = 8 * args.Ns
    t = (np.arange(-Npad, Npad+1) * dt)
    p = np.zeros(t.size)
    c = t.size // 2
    off = len(p_dis)//2
    p[c - off:c - off + len(p_dis)] = p_dis

    # FFT spectrum
    X = dt * np.fft.fftshift(np.fft.fft(np.fft.fftshift(p)))
    Ttot = t.size * dt
    df = 1.0 / Ttot
    f = (np.arange(-t.size/2, t.size/2) * df)
    Pan = P_tri_analytical(f, Tp)

    plt.close('all')
    plt.figure()
    plt.plot(f, np.real(X), label="FFT: Re{P(f)}")
    plt.plot(f, Pan, label="Analytical Tp·sinc^2(f Tp)")
    plt.xlim([-10.0/Tp, 10.0/Tp])
    plt.xlabel("f [Hz]"); plt.ylabel("P(f)"); plt.legend(); plt.tight_layout()

    # PSD
    Ex2 = args.beta**2 * (M**2 - 1) / 3.0
    Sx_anal = (Ex2 / Ts) * (np.abs(Pan)**2)

    plt.figure()
    plt.plot(f, Sx_anal)
    plt.xlim([-5.0/Ts, 5.0/Ts])
    plt.xlabel("f [Hz]"); plt.ylabel("S_X(f)")
    plt.title(f"PSD για M={M}, β={args.beta}, Ts={Ts:.3e}s, AM={args.am}")
    plt.tight_layout()

    if args.save or matplotlib.get_backend().lower().startswith("agg"):
        pf = args.save if args.save else "psd.png"
        # Save both figures by appending suffixes
        import os
        base, ext = os.path.splitext(pf)
        plt.figure(1); plt.savefig(base + "_Pf" + ext, dpi=150)
        plt.figure(2); plt.savefig(base + "_Sx" + ext, dpi=150)
        print(f"Saved plots to {base}_Pf{ext} and {base}_Sx{ext}")
    else:
        plt.show()

if __name__ == "__main__":
    main()
