# 2026.12.0
## New features
- Added `open_biomass_l1ac` to read local standard BIOMASS Level-1a SCS and Level-1c STA products as lazy, chunked scattering-matrix datasets.
- Added Oh surface inversion with roughness, dielectric constant, moisture, and validity-mask outputs, numerical safeguards, and an optional C-compatible calculation mode.
- Added polarisation synthesis with separate `red`, `green`, and `blue` raw-power variables in an xarray Dataset.
- Added single-pixel co-polar and cross-polar signatures and Matplotlib 3D plotting.
- Added polarisation orientation estimation, correction, and combined compensation for S, C3, and T3 inputs.
- Added Freeman two-component decomposition with a configurable conditioning threshold.
- Added Huynen target decomposition with Pauli or lexicographic output bases and dedicated target product types preserved through NetCDF export and import.

## Documentation and tutorials
- Added tutorials for BIOMASS processing, Oh inversion, polarisation synthesis, polarimetric signatures, orientation compensation, Freeman two-component decomposition, and Huynen decomposition.
- Added the polarisation API reference and Freeman two-component theory documentation.
- Added development notebooks for C-PolSARpro parity comparisons and geocoded-data validation.
- Updated the README capabilities overview and documented saving and reopening Huynen target matrices.

## Tests and improvements
- Added unit tests for the new reader, inversion, polarisation operations, and decompositions.
- Preserved spatial coordinates, Dask laziness, and chunking in polarisation synthesis outputs.
- Added validation for non-finite signature pixels and expanded orientation-compensation and boxcar edge coverage.
- Used block-local Oh solver iterations to reduce Dask graph size and suppressed expected numerical warnings in the optional C-compatible mode.

# 2026.6.0
## New features
- Added Wishart H/A/Alpha classification with 8-class H/Alpha and 16-class H/A/Alpha outputs.
- Added supervised Wishart classification from connected training-label regions.
- Added Dubois surface inversion with roughness, dielectric constant, moisture, and validity-mask outputs.
- Added matrix conversion helpers needed by classification and physical inversion workflows.

## Documentation and tutorials
- Added tutorials for Wishart H/A/Alpha classification, supervised Wishart classification, manual labeling, and Dubois surface inversion.
- Added Wishart classifier theory pages and MkDocs navigation entries.
- Added development notebooks for real-data comparison with legacy C-PolSARpro outputs.

## Tests and improvements
- Added unit tests for Wishart classifiers, Dubois inversion, expanded matrix conversions, and validation behavior.
- Added `h_a_alpha` to the validated product schemas so H/A/Alpha results can be reused as classifier inputs.
- Improved invalid-pixel handling, coordinate/attribute preservation, and `uint8` class-map outputs.
- Added tiny diagonal loading in PWF to reduce singular inversion failures.
- Updated package metadata, development environment dependencies, and conda recipe import tests for all submodules, and restricted supported Python versions to 3.12 to avoid performance regressions on newer Python releases.

# 2026.1.2
## New feature
- `open_netcdf_beam` is now able to read calibrated BIOMASS files exported from SNAP.

## Bugfix
- `pauli_rgb` replicates input dimensions instead of looking for y and x. It now works with geocoded data too.

# 2026.1.1
## New feature
- Tutorial notebook to process BIOMASS data on the MAAP platform

## Bugfix and improvements 
- Added some missing S matrix channels in `polmat_to_netcdf`
- Updated the unit test accordingly
- Improved the unit test by using simulated data 
- Simulated data fixture now returns chunked datasets 
- Added a link to the sample dataset in the docs 

# 2026.1.0
## New features 
- Cameron decomposition 
- Pauli RGB visualization for S, C3 and T3 matrices (`util.pauli_rgb`)
- Multilooking operator (`util.multilook`) for all C and T matrices 
- Updated docs 
## Other improvements 
- Moved the legacy PSP bin reading functions to the `dev` module
- Created `conftest.py` to share fake data generation across all unit tests 

# 2025.12.2
## Features
- Freeman-Durden decomposition
- Yamaguchi 4 & 3 component decompositions
- Touzi's TSVM decomposition 
- Van Zyl (1992) 3 component decomposition
- Refined Lee speckle filter 
- PWF (Polarimetric Whitening Filter)
- New function: `polmat_to_netcdf` to write polarimetric matrices to NetCDF files (complex values are not natively handled in NetCDF ). Files written with this function can be read with `open_netcdf_beam`
- PolSARPro is now available as a package on the conda-forge channel
- Updated San Francisco ALOS-1 datasets with the latest JAXA version. Data will be distributed on STEP.
## Improvements 
- Function for automatic data generation to test more polarimetric types for each algorithm (unit tests)
- Add test notebooks for all decompositions for geocoded data 
- Protecting decompositions against division by zero warnings when using geocoded data 

# 2025.12.1
## Bugfixes
- Updated `pyptoject.toml` for conda-forge packaging.

# 2025.12.0
## Bugfixes
- Updated dependencies to match conda recipe.

# 2025.10.0
## Features 
- Definition of and Xarray dataset based structure including: named matrix elements, coordinates (geocoded or SAR geometry), polarimetric type (e.g. S, T3, C4)
- Reader for NetCDF-BEAM files exported from SNAP
- Documentation using mkdocs and hosted on ReadTheDocs https://polsarpro.readthedocs.io
    - Installation guide
    - Tutorials 
    - API reference
    - Theoretical background
- Adapted H/A/Alpha decomposition for the new data structure
- Visualization of data points in the H/Alpha plane  
- Conversion utilities between different polarimetric representations (e.g. S, T3, C4)
- Boxcar filter using 2-D convolutions
- Tutorial notebooks for basic usage and H/A/Alpha
- Updated installation instructions 
## Misc
- Unit tests for decompositions, utilities and readers
- Data validation function ensuring correct structure of input datasets
