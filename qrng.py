import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent / "out"
DEFAULT_SIM = AerSimulator()


def build_qrng_circuit(n: int) -> QuantumCircuit:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc


def qrng_bits(num_bits: int, backend=DEFAULT_SIM, width: int = 8) -> list[int]:
    if num_bits < 0:
        raise ValueError(f"num_bits must be >= 0, got {num_bits}")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if num_bits == 0:
        return []

    shots = math.ceil(num_bits / width)
    qc = transpile(build_qrng_circuit(width), backend)
    mem = backend.run(qc, shots=shots, memory=True).result().get_memory()
    bits = "".join(m.replace(" ", "") for m in mem)[:num_bits]
    return [int(b) for b in bits]


def qrng_int(low: int, high: int, backend=DEFAULT_SIM, max_width: int = 8) -> int:
    if low > high:
        raise ValueError(f"low ({low}) must be <= high ({high})")
    span = high - low + 1
    if span == 1:
        return low

    n = math.ceil(math.log2(span))
    width = min(n, max(1, max_width))
    shots = math.ceil(n / width)
    qc = transpile(build_qrng_circuit(width), backend)

    while True:
        mem = backend.run(qc, shots=shots, memory=True).result().get_memory()
        bitstr = "".join(m.replace(" ", "") for m in mem)[:n]
        val = int(bitstr, 2)
        if val < span:
            return low + val


def hex_token(num_bytes: int = 16, backend=DEFAULT_SIM) -> str:
    if num_bytes < 1:
        raise ValueError(f"num_bytes must be >= 1, got {num_bytes}")
    bits = qrng_bits(num_bytes * 8, backend=backend)
    return f"{int(''.join(map(str, bits)), 2):0{num_bytes * 2}x}"


def monobit_p_value(bits: np.ndarray) -> float:
    n = len(bits)
    if n == 0:
        raise ValueError("bits must not be empty")
    s_obs = abs(np.sum(2 * bits - 1)) / math.sqrt(n)
    return math.erfc(s_obs / math.sqrt(2))


def runs_p_value(bits: np.ndarray) -> float:
    n = len(bits)
    if n < 2:
        raise ValueError("bits must contain at least 2 elements")
    pi = float(bits.mean())
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n) or pi == 0.0 or pi == 1.0:
        return 0.0
    runs = 1 + int(np.sum(bits[1:] != bits[:-1]))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return math.erfc(abs(runs - 2.0 * n * pi * (1.0 - pi)) / denom)


def shannon_entropy(arr_counts: np.ndarray) -> float:
    total = arr_counts.sum()
    if total == 0:
        return 0.0
    p = arr_counts / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def lag1_autocorrelation(bits: np.ndarray) -> float:
    if len(bits) < 2:
        return 0.0
    x, y = bits[:-1], bits[1:]
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def von_neumann(bits: np.ndarray) -> np.ndarray:
    arr = np.asarray(bits, dtype=int)
    usable = (len(arr) // 2) * 2
    if usable == 0:
        return np.empty(0, dtype=int)
    pairs = arr[:usable].reshape(-1, 2)
    return pairs[pairs[:, 0] != pairs[:, 1], 0]


def audit(label: str, bits: np.ndarray) -> dict:
    n_bits = len(bits)
    p_freq = monobit_p_value(bits)
    p_runs = runs_p_value(bits)

    nbytes = n_bits // 8
    byte_vals = bits[: nbytes * 8].reshape(-1, 8) @ (1 << np.arange(7, -1, -1))
    obs = np.bincount(byte_vals, minlength=256)
    _, p_chi = stats.chisquare(obs)

    h_bit = shannon_entropy(np.bincount(bits, minlength=2))
    h_byte = shannon_entropy(obs)
    ac = lag1_autocorrelation(bits)
    ones_frac = float(bits.mean())
    verdict = "PASS" if min(p_freq, p_runs, p_chi) >= 0.05 else "FAIL"

    print(
        f"{label:20s} | n={n_bits:6d} | 1s={ones_frac:.4f} | "
        f"H={h_bit:.6f} | freq_p={p_freq:.4f} | runs_p={p_runs:.4f} | "
        f"chi2_p={p_chi:.4f} | ac={ac:+.4f} | {verdict}"
    )
    return {
        "obs": obs,
        "nbytes": nbytes,
        "h_bit": h_bit,
        "h_byte": h_byte,
        "p_freq": p_freq,
        "p_runs": p_runs,
        "p_chi": p_chi,
        "ac": ac,
        "ones_frac": ones_frac,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim = DEFAULT_SIM

    qc1 = build_qrng_circuit(1)
    fig = qc1.draw("mpl", filename=str(OUT_DIR / "circuit_1qubit.png"))
    plt.close(fig)

    counts1 = sim.run(transpile(qc1, sim), shots=1024).result().get_counts()
    print("1-qubit counts (1024 shots):", counts1)
    fig = plot_histogram(counts1, title="1-qubit QRNG, 1024 shots")
    fig.savefig(OUT_DIR / "hist_1qubit.png")
    plt.close(fig)

    qc3 = build_qrng_circuit(3)
    fig = qc3.draw("mpl", filename=str(OUT_DIR / "circuit_3qubit.png"))
    plt.close(fig)

    counts3 = sim.run(transpile(qc3, sim), shots=4096).result().get_counts()
    print("3-qubit counts (4096 shots):", dict(sorted(counts3.items())))
    fig = plot_histogram(counts3, title="3-qubit QRNG, 4096 shots (8 equally likely outcomes)")
    fig.savefig(OUT_DIR / "hist_3qubit.png")
    plt.close(fig)

    dice = [qrng_int(1, 6, backend=sim) for _ in range(10)]
    print("10 quantum dice rolls:", dice)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"
    password = "".join(alphabet[qrng_int(0, len(alphabet) - 1, backend=sim)] for _ in range(16))
    print("16-char quantum password:", password)
    print("128-bit quantum hex token:", hex_token(16, backend=sim))

    n_bits = 100_000
    bits = np.array(qrng_bits(n_bits, backend=sim), dtype=int)
    print(f"\nGenerated {n_bits} bits. ones = {bits.sum()}  zeros = {n_bits - bits.sum()}")

    print("\n--- Statistical Audit (pass if p >= 0.05) ---")
    ideal_stats = audit("Ideal QRNG", bits)
    obs = ideal_stats["obs"]
    nbytes = ideal_stats["nbytes"]
    print(
        f"Ideal QRNG details: Shannon entropy/bit = {ideal_stats['h_bit']:.6f}, "
        f"entropy/byte = {ideal_stats['h_byte']:.4f}, lag-1 ac = {ideal_stats['ac']:+.5f}"
    )

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(range(256), obs, color="#4c6ef5", width=1.0)
    ax[0].axhline(nbytes / 256, color="red", ls="--", label="expected")
    ax[0].set(title=f"Byte distribution ({nbytes} bytes)", xlabel="byte value", ylabel="count")
    ax[0].legend()
    walk = np.cumsum(2 * bits[:5000] - 1)
    ax[1].plot(walk, color="#12b886", lw=0.8)
    ax[1].set(title="Random walk (first 5000 bits)", xlabel="step", ylabel="position")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "analysis.png", dpi=150)
    plt.close(fig)

    if len(bits) >= 256 * 256:
        img = bits[: 256 * 256].reshape(256, 256)
        fig = plt.figure(figsize=(4, 4))
        plt.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        plt.axis("off")
        plt.title("QRNG bitmap (256x256)")
        fig.savefig(OUT_DIR / "bitmap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.02, 1), ["h"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.93, 0.07], [0.12, 0.88]]))
    noisy = AerSimulator(noise_model=noise)

    nb = np.array(qrng_bits(n_bits, backend=noisy), dtype=int)
    audit("Noisy QPU", nb)

    vn = von_neumann(nb)
    if len(vn) > 0:
        vn_stats = audit("Noisy + Von Neumann", vn)
        vn_mean = vn_stats["ones_frac"]
    else:
        vn_mean = float("nan")
        print("Noisy + Von Neumann  | 0 bits kept")

    rng = np.random.default_rng(42)
    pb = rng.integers(0, 2, n_bits)
    audit("Classical PRNG", pb)

    print(
        f"\nClassical PRNG (NumPy PCG64, fixed seed): ones = {pb.sum()}  "
        "-> same seed always gives the same sequence (deterministic)"
    )
    a = np.random.default_rng(42).integers(0, 2, 10)
    b = np.random.default_rng(42).integers(0, 2, 10)
    print("PRNG run 1:", a, "\nPRNG run 2:", b, " identical:", np.array_equal(a, b))
    q1 = qrng_bits(10, backend=sim)
    q2 = qrng_bits(10, backend=sim)
    print("QRNG run 1:", q1, "\nQRNG run 2:", q2, " identical:", q1 == q2)

    labels = ["QRNG\n(ideal)", "QRNG\n(noisy)", "QRNG noisy\n+ von Neumann"]
    fr = [float(bits.mean()), float(nb.mean()), vn_mean]
    fig = plt.figure(figsize=(6, 4))
    plt.bar(labels, fr, color=["#4c6ef5", "#fa5252", "#12b886"])
    plt.axhline(0.5, color="k", ls="--")
    plt.ylim(0.4, 0.6)
    plt.ylabel("fraction of 1s")
    plt.title("Bias: ideal vs noisy vs debiased")
    fig.savefig(OUT_DIR / "bias.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nDone. Figures saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
