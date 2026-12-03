# Four-point root perturbations for the Turan density of the tetrahedron

The [paper](paper/main.pdf) proves an upper bound of **0.55746702008**. The stationary certificate with the four-root condition omitted gives **0.55747293286**. Subtraction of the two certified targets gives **0.00000591278**. The unrestricted SDP optimum gap remains open.

| Independent 700-round cold control | Exact upper bound |
|---|---:|
| Standard seven-vertex flag squares | 0.55753754325 |
| Standard squares and degree stationarity | 0.55748511864 |
| Degree stationarity and four-root perturbation | 0.55747575113 |

## Verification records

The [exact results](results.json) identify each frozen certificate by SHA-256 and record its exact maximum host score and target. The five model directories under [verification](verification) contain the cold origins and exhaustive verification logs. Both R950 directories also contain the pricing history, the rational host distribution, signed block pairings and the physical residual report. The R950 physical residuals are in (2.88, 2.93] times 10^-7 with the root and (2.92, 2.98] times 10^-7 without it. The gap between the certified targets is an attained difference.

The large certificate JSON files, historical working checkpoints and full publication archive are omitted from this lightweight repository. To check a certificate independently, supply the corresponding file from the full publication package or from a regenerated experiment. For the main theorem:

```sh
python3 -IB verification/independent_verify.py /path/to/r950-with-root/certificate.json --fixed-ablation
```

The checker uses the Python standard library and no external catalogue. Each recorded exhaustive proof covers 1,295,600 isomorphism classes and ends in `PASS`. The host enumeration includes 17,770 repeated representatives arising from deletion ties. A SHA-256 manifest covers every published file except the manifest itself.

## Numerical source

The C++ catalogue generator, C++/MOSEK working-LP implementation, LAPACK separation code and Python search driver are under [code](code). Each numerical search starts from one empty seven-vertex host and zero directions. The two R950 runs use their own primary checkpoints and seven subsequent spectral exchanges. The three-level table uses primary incumbents at 700 rounds. The declared final pricing sets and the number of working LP solves can differ by arm.

To regenerate the experiments, install the versions in `code/requirements.txt` in a separate Python environment. The build also uses the MOSEK 11.2 C SDK and a valid license, a C++20 compiler, OpenMP, and OpenBLAS development libraries on x86-64 with BMI2. Point `MOSEK_HOME` at the SDK platform directory containing `h` and `bin`, set `MOSEKLM_LICENSE_FILE` to the license path, and set `TURAN_PYTHON` to the numerical environment's Python executable. Then run:

```sh
bash code/reproduce_final.sh /absolute/path/to/new-run
```

The numerical driver writes to a new directory, builds the catalogue locally and materializes each new proof there. Floating-point solver versions, hardware and thread scheduling can change the numerical trajectory. The exact replay uses the frozen certificate bytes. The adapter in `code/lpsdp` includes the upstream GPL-3.0 license from Bernard Lidicky's lpsdp project (revision d87e9a696fc3870a5e7fbf65148fa40d01da3650). The independent checker includes the attribution and license of the earlier Round 12 project.

## Rebuild the manuscript

```sh
bash paper/build.sh
```

The build uses pdfLaTeX and BibTeX with the packages listed in `paper/main.tex` and checks the final TeX log for warnings and box diagnostics.
