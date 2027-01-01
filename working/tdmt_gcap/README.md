# Working files: TDMT and gCAP on synthetic records

Scratch code behind the comparisons in PR 1, shared as it is. Not for merging.

- `build.sh` fetches and compiles both programs: TDMT from https://github.com/AI4EPS/INVerse and gCAP from
  https://github.com/wangliang1989/oh-my-cap (GPL-3.0), at the commits used. `stub.c` replaces `design` and `apply`, the two
  SAC library routines gCAP calls to filter. They stop the program if called, so gCAP's own filters must stay off.
- `mt_lib.py`: loads the Green's functions; helpers.
- `tdmt_compare.py`: `helm` writes Helmberger-format files and `tdmt` writes `mt_inv.in`, runs TDMT and reads `mt_inv.out`.
- `gcap_compare.py`: `sac` writes SAC files and `gcap` writes the control input, runs gCAP and reads `ev/7.out`.

Run from the top of the repository, after `python -m examples.moment_tensor` has downloaded two of the three data files
(the third, `geysers_mw5_waveforms.npz`, is in the same release and supplies the azimuths and distances):

    bash working/tdmt_gcap/build.sh
    python working/tdmt_gcap/tdmt_compare.py
    python working/tdmt_gcap/gcap_compare.py

## TDMT

Run `tdmt` with no arguments in the folder that holds `mt_inv.in`:

    8 7 0 6 0                          stations, depth, distance weight (0 off), 6 = full tensor or 5 = deviatoric, plot
    s0 27.626 313.56921 1 205          data file, distance, azimuth, first sample, samples     (one line per station)
    g0 0 205                           Green's function file, first sample, samples            (one line per station)

- A first sample of 0 in a data line makes TDMT search for the time shift. To switch the search off, the script puts one
  extra sample in front of the data and gives 1.
- Data files hold T, R, Z. Green's function files hold TSS, TDS, RSS, RDS, RDD, ZSS, ZDS, ZDD, REX, ZEX. TDMT multiplies
  the last five by -1 on reading, so the script writes them multiplied by -1.

## gCAP

Run `cap ev 7` (event folder, depth) in `gcap_run/`, with this on standard input. `cap.pl` normally writes it:

    35 100 0 8 0 0 0.01 0.5            longest P and surface windows (s), largest shift of each (s), repeat, bootstrap, first-motion threshold, tie
    0 0                                Vp/Vs, rigidity (only for potency)
    0 0 0                              velocities for default windows (off)
    0 0 1 0.01                         distance power for P and surface waves (off), P weight, degrees of freedom per sample
    0                                  plot
    0 0                                integrate to displacement (off), threshold for other minima
    ./g                                Green's function folder, without the depth
    1 1 1                              sample interval, source duration, rise time (s)
    -1 -1 -1 -1                        filter corners: negative is off
    5.0 0.1                            starting Mw, step
    0 0.1                              starting ISO, step
    0 0.1                              starting CLVD, step
    0 360 10                           strike range, step
    0 90 10                            dip
    -180 180 10                        rake
    8                                  stations
    s0 0 0 0 1 1 1 0 0                 station, Green's function name, weights (P vertical, P radial, surface vertical, radial, transverse), P time, surface-wave shift

- Records are `ev/s0.t`, `.r`, `.z`; SAC headers `t3` and `t4` set the window. The P windows are switched off here.
- Green's functions are `g7/0.grn.0` to `.b`, with P and S times in `t1` and `t2`. The sign of TDS, RSS, ZSS, REX and ZEX
  is the reverse of TDMT's; the table `code` in the script gives each suffix.
- The output moment is in N m, and its tensor is in the order Mxx, Mxy, Mxz, Myy, Myz, Mzz. gCAP's shortest source time
  function delays the synthetics by one sample, which is why the script always allows a shift of at least 1 s.
