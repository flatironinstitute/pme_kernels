"""The aliasing error of the potential for the SI kernels of si_coarsest.py.

Section 4.2 of the paper states that the pair error of the potential, (4.4) with e(x, y) in place of its gradient,
has the error ratio 1 - 1/prod_alpha T^2(h xi_alpha) of each mode when the influence function minimizes this error.
This program compares B_P, the psi_0 kernel, and phi_P^* in the error of the potential on the coarsest grid of
phi_P^*, for every order and tolerance of si_coarsest_record.json, as Section 5.2 compares them in the AD force
error: B_P and phi_P^* in the limit of large boxes, and the psi_0 kernel, with the bandwidth c_w that minimizes its
error of the potential, in the box of side length BOX r_c. The mean-square potential of a mode of the smooth part is
its mean-square force divided by |xi|^2, so the weights of si_coarsest.band() are divided by |q|^2. The relative
error of the potential has no limit of large boxes, since the mean-square potential of the band grows with the box;
the program reports the ratio of the errors of two kernels on the same band, which has a limit for kernels that
conserve charge and dipole moment. For comparison, it reports the same ratios for the AD force error, and it checks
the ratios in the limit with the spherical product rule of si_coarsest.sphere(). Writes records/si_potential.json.
NumPy only. Run with OPENBLAS_NUM_THREADS=1.
"""
import json

import numpy as np

import refinement as ref
import si_coarsest as co

DEST = co.DEST
STEM = 'si_potential'


def potential_error(P, sigma, data, parts):
    """The relative aliasing error of the potential on the band data = (c_s, q, (index, weights)) of band() or
    sphere(), on the grid sigma; infinite if phi_hat falls below the floor of si_design."""
    _, base, (index, W) = data
    alias, _, _, f = co.terms(P, base/sigma, parts)
    if f.min() < co.d.FLOOR:
        return float('inf')
    # alias = T - 1 at each coordinate; 1 - 1/prod T^2 without cancellation.
    eta = -np.expm1(-2*np.sum(np.log1p(alias[index]), axis=1))
    w = W/np.sum(base[index]**2, axis=1)
    return float(np.sqrt(w@eta/w.sum()))


def tune(P, sigma, data):
    """The bandwidth c_w of the psi_0 kernel that minimizes its error of the potential on the grid sigma."""
    c, value = ref.minimize(lambda x: potential_error(P, sigma, data, co.kernel_parts(P, 'prolate', c=x)),
                            np.linspace(.3, 2.5, 111)*np.pi*P)
    return float(c), float(value)


def main():
    record = json.loads((DEST/'si_coarsest_record.json').read_text())['results']
    rows = []
    for r in record:
        if r.get('sigma') is None:
            continue
        eps, P, sigma = r['tolerance'], r['P'], r['sigma']
        design = co.kernel_parts(P, 'design', g=r['legendre_coefficients'])
        spline = co.kernel_parts(P, 'spline')
        limit, box, sphere = co.band(eps), co.band(eps, L=co.BOX), co.sphere(eps)
        cw, prolate = tune(P, sigma, box)
        force_cw, force_prolate = co.tune(P, sigma, box)
        row = dict(tolerance=eps, P=P, s=sigma,
                   design=potential_error(P, sigma, limit, design),
                   spline_ratio=potential_error(P, sigma, limit, spline)/potential_error(P, sigma, limit, design),
                   spline_ratio_sphere=(potential_error(P, sigma, sphere, spline)
                                        / potential_error(P, sigma, sphere, design)),
                   prolate_ratio=prolate/potential_error(P, sigma, box, design), prolate_cw=cw,
                   force_spline_ratio=co.evaluate(P, sigma, limit, spline)/co.evaluate(P, sigma, limit, design),
                   force_prolate_ratio=force_prolate/co.evaluate(P, sigma, box, design), force_prolate_cw=force_cw)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    keys = ('spline_ratio', 'spline_ratio_sphere', 'prolate_ratio', 'force_spline_ratio', 'force_prolate_ratio')
    summary = {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in keys}
    summary['cases'] = len(rows)
    print('RANGES', summary, flush=True)
    out = dict(definition=__doc__.strip(), box=co.BOX, summary=summary, rows=rows)
    (DEST/(STEM+'.json')).write_text(json.dumps(out, indent=1)+'\n')


if __name__ == '__main__':
    main()
