# Quantum Random Number Generator (QRNG) & Statistical Tester

**Project Level:** Intermediate (Quantum Computing Internship — Project 11)

A single-file Qiskit implementation (`qrng.py`) that generates random bitstreams from quantum superposition (`H` gate + `Z`-basis measurement), audits statistical quality against a classical PRNG, simulates QPU readout/gate noise with Von Neumann debiasing, and exposes unbiased integer and hex-token utilities.

## Project Structure

- `qrng.py` — Single-file QRNG pipeline (circuits, sampling, `qrng_int`, `hex_token`, statistical audit, noise simulation, Von Neumann debiasing, and plots).
- `requirements.txt` — Minimal dependencies (`numpy`, `scipy`, `matplotlib`, `qiskit`, `qiskit-aer`, `pylatexenc`).
- `out/` — Generated circuit diagrams, histograms, byte distribution, random walk, bitmap, and bias comparison charts.

## Setup & Run

```bash
pip install -r requirements.txt
python qrng.py
```

## Key Functions in `qrng.py`

- `build_qrng_circuit(n)` — Builds an `n`-qubit Hadamard + measurement circuit.
- `qrng_bits(num_bits, backend, width)` — Collects chronological random bits via `memory=True` (`get_memory()`).
- `qrng_int(low, high, backend)` — Unbiased bounded integers using rejection sampling (no modulo bias).
- `hex_token(num_bytes, backend)` — Generates cryptographic hexadecimal tokens (e.g., 128-bit tokens for `num_bytes=16`).
- `audit(label, bits)` — Runs monobit frequency, Wald–Wolfowitz runs, byte-level Pearson chi-square, Shannon entropy, and lag-1 autocorrelation tests (`PASS` if `p >= 0.05`).
- `von_neumann(bits)` — Pairwise extractor (`01 -> 0`, `10 -> 1`, discard `00`/`11`) to remove static hardware bias.

## Sample Output

```text
1-qubit counts (1024 shots): {'0': 503, '1': 521}
3-qubit counts (4096 shots): {'000': 528, '001': 495, '010': 548, '011': 451, '100': 530, '101': 506, '110': 515, '111': 523}
10 quantum dice rolls: [1, 6, 1, 5, 4, 3, 2, 4, 3, 6]
16-char quantum password: weqJLMibxUsDoUNo
128-bit quantum hex token: 83f698cec38d9b1a79dbd7a12482a7c2

--- Statistical Audit (pass if p >= 0.05) ---
Ideal QRNG           | n=100000 | 1s=0.4988 | H=0.999996 | freq_p=0.4632 | runs_p=0.3355 | chi2_p=0.2797 | ac=-0.0030 | PASS
Noisy QPU            | n=100000 | 1s=0.4773 | H=0.998515 | freq_p=0.0000 | runs_p=0.0000 | chi2_p=0.0000 | ac=-0.0022 | FAIL
Noisy + Von Neumann  | n= 25078 | 1s=0.4955 | H=0.999940 | freq_p=0.1499 | runs_p=0.8002 | chi2_p=0.4182 | ac=-0.0016 | PASS
Classical PRNG       | n=100000 | 1s=0.5009 | H=0.999998 | freq_p=0.5735 | runs_p=0.3962 | chi2_p=0.3956 | ac=-0.0027 | PASS
```

## Generated Figures (`out/`)

- `out/circuit_1qubit.png` & `out/hist_1qubit.png`
- `out/circuit_3qubit.png` & `out/hist_3qubit.png`
- `out/analysis.png` — Byte distribution and 5,000-step random walk
- `out/bitmap.png` — 256×256 random bit image
- `out/bias.png` — Ideal vs. noisy vs. Von Neumann debiased fraction of 1s

## References

- Qiskit Documentation & Tutorials (IBM Quantum)
- Qmunity Tutorials — Quantum Random Number Generator
- NIST SP 800-22 Statistical Test Suite (Monobit & Runs tests)
