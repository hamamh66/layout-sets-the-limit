# Layout sets the limit

**Certified bounds for phase-only beam shaping with coherent laser arrays**

Software and notebook by H. Hamam. Release 1.0.0 accompanying manuscript version 3. MIT license.

[Zenodo archive](https://doi.org/10.5281/zenodo.25724696) · [GitHub](https://github.com/hamamh66/layout-sets-the-limit)

## Verify the principal results

Extract the complete release into one directory. With Python 3.10+ and NumPy run the following in that directory. Leave assertions enabled.

    python3 certify.py

The checker uses integers and rational numbers. It checks coverage of the pitch and orientation domain, symmetry, leading minors, residual error allowances, aperture, spacing and peak-normalized feasible errors. No optimizer is required. The four witness files define the problem instances. Cell keys give p, q and side in millionths where (p,q) is pitch times (cosine, sine) of orientation. Cells contain weighted residuals in millionths and diagonal witnesses in units of 1e-15. The designs store positions in millionths and phases in microradians. The console printout is rounded for inspection. See verified.txt. A negative reduction for the seven-emitter open cross with a ring means the comparison is inconclusive.

## Numerical studies

Install the packages in requirements.txt. Run in a working copy since the generation scripts overwrite results. Floating-point optimization can vary by platform. Layout_Certificates.ipynb provides the checks and plots. The notebook requires a Jupyter kernel with the same packages.

- reference.py reproduces the zero-angle hexagon search and mean in-mask energy fractions in reference.json.
- core.py defines the models and phase optimization. search_layouts.py proposes free layouts. make_witness.py regenerates the reference certificates while retaining the stored designs.
- makefigs.py figures draws both figures after creating a figures directory.
- tolerance.py produces tolerance.json, including 5000 perturbations for each combination. Its narrower pilot hexagon search is superseded by reference.py in Table 1. This is an optical sensitivity study without rejection of perturbed positions.
- numerics.py produces numerics.json. Use the fine-grid section for the sampling study. The crop section retains the earlier unconstrained comparison for audit only. Do not use that section for the version 3 reconstruction.
- spacing.py produces spacing.csv for the version 3 comparison. Use the minimum of each error column separately within each emitter count and waist. Units are 1000 times the mean squared error. The symmetric 255 by 255 grid uses a frequency increment of 1/1024 and the analytical Gaussian far-field intensity envelope. The search optimizes every fourth sample and evaluates all samples. It considers 16 nearest-neighbor distances starting at twice the field waist. No statement of continuous coverage is made for this experiment.
- fig7.csv and fig19.csv are estimated coordinates from the article by Mills et al., Optica 13 (2026), DOI 10.1364/OPTICA.615645. They are figure-derived estimates. The authors' original archived simulation inputs were unavailable.

The software license covers the author's code. Cite H. Hamam, Layout sets the limit, version 1.0.0 (2026). The article authorship is distinct from the software authorship.
