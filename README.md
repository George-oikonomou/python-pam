# PAM and Gray Code

Python program that generates Gray codes, maps a bit stream to an M-PAM waveform with triangular pulses, and computes its power spectral density.

![PAM waveform](docs/images/waveform.png)

![Power spectral density](docs/images/psd.png)

## Commands
| Command | What it does |
|---|---|
| `A` | Gray codes, built recursively and iteratively, and checked against each other |
| `B` | Bits to Gray-mapped symbols to waveform, at 1 Gbit/s |
| `C` | Power spectral density of the signal |

`--am` picks the modulation from its last digit: even gives 4-PAM, odd gives 8-PAM.

## Run
```bash
pip install -r requirements.txt
python pam.py A --n 2 3 4
python pam.py B --am 8 --Ns 32 --random 2048 --save waveform.png
python pam.py C --am 8 --Ns 64 --save psd
```

`report.pdf` (Greek) explains the theory and results. It refers to `pam.py` by its original file name.

---
[George Oikonomou](https://github.com/George-oikonomou). Built for the Telecommunication Systems course, Harokopio University of Athens.
