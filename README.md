# Four-Point Root Perturbations for the Turán Density of the Tetrahedron

The [paper](paper/main.pdf) proves that the Turán density of the tetrahedron $K_4^{(3)}$ satisfies

$$\pi(K_4^{(3)}) \le \frac{6968337751}{12500000000} = 0.55746702008.$$

In a matched cold-start control omitting the four-point root perturbation blocks, we certify $0.55747293286$, giving an attained improvement of $0.00000591278$ at the level of explicit certificates. The unrestricted SDP optimum gap remains open.

| Independent 700-round cold control | Exact upper bound |
|---|---:|
| Standard seven-vertex flag squares | `0.55753754325` |
| Standard squares + degree stationarity | `0.55748511864` |
| Degree stationarity + four-root perturbation | `0.55747575113` |

## Pure Exact Integer Verification (Why the Bound Is Unconditionally Trustworthy)

A core design principle of this work is **complete proof–search decoupling**: the mathematical validity of the upper bound in Theorem 1.1 does **not** depend on the correctness, numerical precision, or convergence of MOSEK, OpenBLAS, or any floating-point SDP/active-set search algorithm.

Every certified upper bound reported in the paper has passed **pure exact integer verification** using [`code/verify.py`](code/verify.py), which:
- uses **only the Python standard library** (zero third-party dependencies, zero floating-point arithmetic, zero rounding error, and no external host catalog);
- enumerates all $964$ six-vertex $K_4^{(3)}$-free isomorphism classes from scratch, scans all $2^{15}$ link graphs per class ($13{,}051{,}375$ legal extensions), and scores all $1{,}313{,}370$ canonical seven-vertex rows—exhaustively covering all $1{,}295{,}600$ seven-vertex $K_4^{(3)}$-free isomorphism classes (including $17{,}770$ deletion-tie duplicates);
- reconstructs every Gram matrix numerator in exact arbitrary-precision integer arithmetic via radix polynomial encoding (Kronecker substitution) and compares every host score against the published rational target by exact integer cross-multiplication;
- independently checks the five-vertex conditional Jensen criterion ($\kappa < 1$) in exact rational arithmetic over all $5! = 120$ labellings of all $23$ admissible five-vertex $3$-graphs, eliminating any circularity in the auxiliary parameter $A = 9/16$.

All frozen verification logs, cold-start provenance records, physical residual audits, and certificate SHA-256 digests are archived in [`code/results/results.json`](code/results/results.json) and [`code/results/`](code/results/). Given any frozen certificate JSON from the accompanying publication archive, anyone can independently reproduce the `PASS` verdict with:

```sh
python3 -IB code/verify.py /path/to/r950-with-root/certificate.json --fixed-ablation
```

## Repository Structure

```text
.
├── paper/
│   └── main.pdf            # Compiled manuscript
└── code/                   # Unified search, verification, C++ kernels, and frozen results
    ├── verify.py           # Standalone stdlib-only exact integer certificate verifier
    ├── model.py            # Native SDP generation, orbit compression, and 7! / full-catalog checks
    ├── search.py           # Cold-start active-set SDP search (with S3 root-symmetry separation)
    ├── exchange.py         # Spectral Gram compaction and projected spectral exchange
    ├── pricing.py          # Full-catalog host pricing and working-LP dual expansion
    ├── certify.py          # Dyadic rationalization, checkpoint proof, comparison, and residual audit
    ├── build.sh            # Builds C++20/MOSEK/OpenBLAS native binaries
    ├── reproduce.sh        # End-to-end reproduction of 700-round controls and locked R950 proofs
    ├── requirements.txt
    ├── cpp/                # C++20 catalog generator, native master LP, and lpsdp adapter
    └── results/            # Frozen verification logs, exact results.json, and physical residual audits
```

## Reproducing the Numerical Search

To regenerate the numerical experiments from scratch, install `code/requirements.txt` in a Python environment on an x86-64 Linux machine with a C++20 compiler, OpenMP, OpenBLAS, and the MOSEK 11.2 C SDK + license. Set `MOSEK_HOME`, `MOSEKLM_LICENSE_FILE`, and `TURAN_PYTHON`, then run:

```sh
bash code/reproduce.sh /absolute/path/to/new-run
```

## Acknowledgments and Upstream Code

This repository builds upon and gratefully acknowledges the following open-source projects and tools:

- **`lpsdp` by Bernard Lidický and Jan Volec** ([https://github.com/BLL4/lpsdp](https://github.com/BLL4/lpsdp), revision `d87e9a696fc3870a5e7fbf65148fa40d01da3650`, licensed under GPL-3.0; companion paper *Solving large SDPs from flag algebra problems*, arXiv:2610.33850): the cutting-plane SDP/LP master adapter in [`code/cpp/lpsdp/`](code/cpp/lpsdp/) is adapted directly from `lpsdp` and retains its upstream GPL-3.0 license ([`code/cpp/lpsdp/LICENSE`](code/cpp/lpsdp/LICENSE)).
- **`tetrahedron-turan` (Round 12 verifier)** ([https://github.com/Ferry1231/turan-tetrahedron](https://github.com/Ferry1231/turan-tetrahedron), licensed under Apache-2.0): the standalone exact integer verifier [`code/verify.py`](code/verify.py) builds on the Round 12 verification codebase and retains its license and attribution in [`code/LICENSE`](code/LICENSE) and [`code/NOTICE`](code/NOTICE).
- **MOSEK** ([https://www.mosek.com/](https://www.mosek.com/)) and **OpenBLAS** ([https://www.openblas.net/](https://www.openblas.net/)): used exclusively during the numerical LP/SDP search phase (completely decoupled from exact integer verification).
