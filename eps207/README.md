# The course algorithms, one short file each

Each file is the core of one research code, written to be read. Its example plants a known answer, checks that the
algorithm finds it, and draws the figure. Picking and template matching use real waveforms and noise; the others are
synthetic.

| File | Algorithm | Research code |
|---|---|---|
| `magnitude.py` | least squares with error bars; maximum-likelihood *b*-value | SeismoStats |
| `picking.py` | convolutional picker: network, training loop, peak picking | PhaseNet |
| `association.py` | expectation-maximization, each cluster an earthquake | GaMMA |
| `location.py` | Gauss-Newton with Huber weights | ADLoc |
| `template_matching.py` | normalized cross-correlation, detection, time shifts | CCTorch |
| `relocation.py` | double difference, sparse least squares with Huber weights | HyperDD |
| `focal_mechanism.py` | grid search on first motions | SKHASH |
| `moment_tensor.py` | linear least squares on waveforms | TDMT; gCAP adds time shifts |
| `tomography.py` | straight rays and automatic differentiation | ADTomo |

Run an example from the top of the repository, with the packages in `requirements.txt`:

    python -m examples.location      # writes examples/figures/location.png

## Conventions

- Units are s, km, km/s and degrees. x is east, y north and z down; `focal_mechanism.py` and
  `moment_tensor.py` use x north, y east, as their field does.
- Tables are data frames with QuakeFlow's column names: `stations` (`station_id`, `x_km`, `y_km`, `z_km`), `picks`
  (`station_id`, `phase_type`, `phase_time`) and `events` (`event_index`, `x_km`, `y_km`, `z_km`, `time`). The research
  codes read the same picks. For positions, GaMMA also needs the stations' `longitude` and `latitude`; HyperDD and ADTomo
  need `longitude`, `latitude` and a depth or elevation in place of `x_km`, `y_km`, `z_km`.
- Two steps join the files. After picking, `phase_time` is the start of the record plus `phase_index` divided by the
  sampling rate. After association, drop the false picks (`event_index` of -1) before relocation.
- The Earth is uniform: `velocity = {"P": 6.0, "S": 3.47}`. Only `moment_tensor.py` takes Green's functions of a layered
  Earth, in cm for a moment of 1e20 dyne-cm (1e13 N m), as TDMT does. Layers and 3-D structure are left to the research codes.
- One symbol means one thing in every file: `m` the unknowns, `G` the matrix of derivatives, `r` the residual (observed
  minus predicted), `w` the weights, `sigma` the error of the data.
