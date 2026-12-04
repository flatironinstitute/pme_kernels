# Design programs

These are the programs that computed the kernels and the results of Sections 5.1 and 5.2 of the paper. They write their
results to `records/`, and `export.py` turns the records into `../data/`. NumPy only; run with `OPENBLAS_NUM_THREADS=1`.

```
cd design
OPENBLAS_NUM_THREADS=1 python inverse_splits.py             # C^2 splittings -> records/inverse_splits_record.json
OPENBLAS_NUM_THREADS=1 python si_coarsest.py --workers 12   # SI kernels     -> records/si_coarsest_record.json
python export.py                                            # records -> ../data
```

- `inverse_splits.py`: for each `ν = 1, …, 6` and tolerance, the window function of the C² splitting, an
  expansion in the fewest even PSWFs that admit the conditions `R_ν^(j)(1) = 0`, `j ≤ 2` (null vector of a small linear
  system; a closed form for `ν ≤ 3`), and its truncation error; about 16 seconds in all.
- `c2_split_fewest.py`: the C² Coulomb splitting, and the truncation errors of the C² and `ψ₀` Coulomb splittings on
  the grids of a box of side length `10 r_c` (Section 5.1; `records/c2_split_coulomb_record.json`); about a minute.
- `si_coarsest.py`: for each order `P = 4, …, 10` and tolerance, the minimum `E*(s)` of the relative aliasing error of
  the AD forces over the admissible kernels `φ = B₂ * g` (`g` an expansion in 64 even PSWFs) on a sequence of grids,
  and the coarsest grid on which it meets the tolerance, with the B-spline and the `ψ₀` kernel for comparison. Each
  minimization takes a few seconds, and the search for `s*` about a minute for each order and tolerance; the whole
  study, with its comparisons and checks, about 15 minutes on 14 cores. Other options: `--checks` (constraints between
  collocation points, errors on finer grids; `records/si_coarsest_checks.json`), `--tables 5 128` (accuracy of the
  tables; `records/si_coarsest_tables_d5_m128.json`), `--curves` and `--frontier` (the errors of the three kernels and
  `E*(s)` on 29 grids, Figure 5.2), and `--charge` (Figure 2.1).
- `si_figures.py`: data of Figure 5.1.
- `si_potential.py`: the errors of the potential of `B_P`, the `ψ₀` kernel, and `φ*_P` on the coarsest grid of `φ*_P`
  (Section 5.2; `records/si_potential.json`); about four minutes.
- The remaining files are modules that these programs import: PSWF bases, cell integrals of the alias sums,
  the AD error, and the sequential quadratic programming method.
