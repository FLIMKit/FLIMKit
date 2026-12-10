# Changelog

## [Unreleased]

## [0.16.3] - 2026-12-10

### Added
- FLIMKit checks for a newer release, and newer versions of the installed add-ons, a few seconds after it starts. When something is out of date, a window lists it, and Update installs each one the way it was installed: the app download for the compiled app, `update.py` for a clone on `main` or `dev`, and pip for a pip install or a pip-installed add-on. Skip this version hides it until something newer comes out.

### Changed
- Releases no longer carry the add-ons' wheels. They were copies frozen on release day, and the anisotropy add-on was left out. The Plugins menu and the update window fetch the latest from PyPI.

### Fixed
- The Files tab in Preferences scrolls, so the Cellpose-SAM download is reachable on Windows.

## [0.16.2] - 2026-12-10

0.16.1 was tagged but its app build failed, so it was never released. Its changes are in this release.

### Added
- A Plugins menu next to Tools installs or updates the add-ons named in the FLIMKit/flimkit-addons list: the FLIMKit bridge, the web UI, MuFLE, time-resolved anisotropy and the z-stack explorer. It downloads the add-on's pure-Python wheel from PyPI, checks it against PyPI's SHA-256, and saves it into `~/.flimkit/plugins/`, so the compiled app gets add-ons without anyone downloading files by hand. The list is fetched in the background a few seconds after FLIMKit starts, so an add-on can be added without a FLIMKit release, and only `flimkit-` packages are accepted from it.
- Each release carries the add-ons' wheels next to the apps, for installing without internet.
- File > Preferences > Files has a Download Cellpose model button with a progress bar, so the 1.2 GB Cellpose-SAM model can be fetched ahead of time instead of on the first Segment Cells or cell mask run, where the only sign of progress was in the log. It goes to the folder Cellpose itself uses, `~/.cellpose/models`, and the download checks HTTPS certificates.

### Fixed
- Segment Cells and the cell mask failed in the compiled 0.16.0 app with "operator torchvision::nms does not exist". torchvision loads its compiled operators from a file next to its package rather than by import, so the app build left that file out. The build now bundles it, and a frozen test app ran a Cellpose-SAM segmentation with it.

## [0.16.0] - 2026-12-09

### Added
- Segment Cells in the ROI Analysis tab. One click adds every cell in the image as its own polygon region, so each can be fitted and exported like any other ROI. Cellpose-SAM finds the cells by default, run at full resolution rather than the 224×224 the pre-fit cell mask uses. A Cell diameter box passes the cell size to Cellpose: on Ado_1 it found 320 spots with the box blank and 6 cells at 150 px.
- An Intensity threshold segmenter for Segment Cells, for images where Cellpose-SAM misses the cells. It takes each connected region above an Otsu threshold, so touching cells are one region.
- Cell segmenter plugins (`@segmenter`). A plugin that returns a label image, InstanSeg or Mesmer for example, shows up next to Cellpose-SAM in the Segment Cells list.

### Changed
- Per-tile fits handle each decoded tile once instead of copying and summing it several times. A 124-tile core with an intensity threshold takes 37 s instead of 73 s on an M4 Mac, and the maps are bit-identical.

### Fixed
- Opening a stitched ROI kept the previous FOV's intensity image, lifetime map and file path. Regions drawn on the stitched image took their statistics from the old lifetime map and were saved into the old FOV's session file, and Fit ROI Decay fitted them against the PTU in the Single FOV form. The stitched image's own intensity and lifetime maps are used now, its regions are no longer saved into another FOV's session, and Fit ROI Decay refuses on a stitched image, since its regions have no PTU of their own.

## [0.15.4] - 2026-12-07

### Fixed
- Stitching stopped with a zero-size array error in 0.15.3 when neighbouring tiles did not overlap, at tile sizes such as 64 or 1024 px, or when the tile grid had a gap. Pairs that overlap by less than 4 px are now left out of the registration.

## [0.15.3] - 2026-12-07

### Fixed
- Tile registration cut the overlap strips at the tile pitch rounded to 10 px, so a 461 px pitch was treated as 460 and the difference was added at every row step. Strips are now cut at each pair's spacing in the metadata.
- Registration pinned tiles at 0 when columns drifted upward, which put the top row out of place. All tiles are now shifted together once registration is done.
- The x offset measured between columns was discarded. It is now applied.
- A missing or unreadable PTU moved every later tile onto its neighbour's registered position. Each tile now keeps its own.

On a 124-tile Stellaris core the median seam error went from 3.1 to 1.2 px within rows and from 1.9 to 1.7 px between rows. The largest between-row error went from 9.0 to 11.8 px. `fitter_version` stays at 29.

## [0.15.2] - 2026-12-04

### Added
- Plugins can register settings with `register_setting`, which appear as dropdowns under Plugin settings in `File > Preferences... > Plugins` and are read with `get_setting`. A setting is either a list of choices or a whole number in a range (`kind='int'`).
- A fit backend can take the per-pixel distribution fit with two or more components through `batch_dist_fit`, which receives the start point, bounds and IRF the CPU path uses. A backend without it, or one that returns `None`, leaves the fit on the CPU as before.
- A fit backend can score the summed fit's differential evolution a generation at a time through `summed_de_cost`, which returns a cost for the whole population; the DE then runs with SciPy's `vectorized=True`, which follows the same path as one candidate at a time. A backend without it, or one that returns `None`, leaves the DE as before. The tail-only and distribution summed fits do not use it.
- A fit backend that sets `dist_scan_blocked = True` gets one-component distribution scans of images over 1 GB, which FLIMKit otherwise keeps on the CPU because its built-in GPU backends do not split the scan.

### Changed
- Free-tau per-pixel fits in numba, numba.cuda and torch step along the exact slope of the Poisson deviance. Their steps used (model - data) / model with the model floored at one count, which is the slope only where the model is at least one count and the data are positive, so they stopped above the minimum at low counts and on background-subtracted data. On 30 synthetic bi-exponential pixels the deviance sat up to 4.7 above the minimum at 100 photons, 0.5 at 1,000, and 2.9 with negative bins; it is now within 0.01. `fitter_version` goes to 29.

### Fixed
- The summary table after a per-tile fit failed with an UnboundLocalError whenever its χ² rise row was skipped: a function-local `import numpy as np` made `np` local to the whole function. numpy is now imported once at the top of the GUI module.
- `tile_fit --intensity-threshold` on the command line passed the threshold on as a string, and the fit failed comparing it with the pixel intensities. It is now read as an integer, as in the batch CLI. The GUI and the interactive prompts were not affected.

## [0.15.1] - 2026-11-30

### Added
- An ICS (Image Cytometry Standard) reader for files holding a decay per pixel. It reads ICS v2 single files and v1 .ics + .ids pairs, gzip or uncompressed. The laser repetition rate is read from the header, or from the .ics.json sidecar. A 1024 x 1024 file with 512 bins loads in 0.9 s. The lifetimes haven't yet been compared against a PTU export of the same field.

### Fixed
- Stitch then fit with the tail model, the tile-fit consensus, the pooled series fit, Fit ROI Decay and the phasor-cursor fit ignored the fit window, the exclusion bands and the IRF shift bound from Expert Settings and the CLI. They now use them, as the single-FOV, batch, timelapse and z-stack fits already did. Fits with the defaults are unchanged. `fitter_version` goes to 28.
- Per-pixel distribution fits with two or more components on the CPU fitted the centres and widths in seconds beside amplitudes in counts, so the optimizer took a step of a fraction of a nanosecond for no change and stopped after about ten evaluations, close to where it started. They now work in nanoseconds, as the free-tau fits have since 0.13.0, and fit the Poisson likelihood rather than a chi-squared weighted by the observed counts. On nine known-truth two-component Gaussian images (three lifetime pairs at 1,000, 10,000 and 100,000 photons per pixel) none of 48 sampled pixels per image now ends more than 4 deviance units above the best fit at the true centres and widths, and 90 % end at or below it, and the median error on the long centre at 10,000 photons went from 0.08 to 0.30 ns to 0.08 to 0.13 ns. Fitting the counts-weighted chi-squared to convergence instead was worse, with the long centre up to 1.0 ns low.
- Summed distribution fits had the same problem. `lm_multistart` stopped early: on a single Gaussian lifetime distribution (2.0 ns, width 0.3 ns) at 10<sup>6</sup> photons it gave 2.041 ns and a width of 0.183 ns at a reduced chi-squared of 0.646, and on a 0.6 and 4.0 ns pair it gave 0.92 and 2.84 ns at 6.20. It now gives 1.999 ns and 0.306 ns at 0.574, and 0.62 and 4.07 ns at 1.010, the same as differential evolution. The polish after differential evolution now finishes too, so DE distribution fits change slightly: on the 0.6 and 4.0 ns pair the reduced chi-squared went from 1.022 to 1.010, the centres moved by 0.006 and 0.034 ns, and the widths moved from 0.13 and 0.29 ns to 0.19 and 0.16 ns against a truth of 0.1 and 0.4 ns, which says the widths are poorly constrained at this photon count. Discrete fits are unchanged.
- The torch and MLX backends solved the fixed-tau amplitudes as least squares with negative values set to zero, which isn't NNLS: when one amplitude wants to go negative, the others are left where the negative fit put them. They now solve every column subset and keep the best one that is non-negative, which matches `scipy.optimize.nnls` to 1e-6 on test data. On a synthetic two-component image on an NVIDIA GPU the CPU and the GPU disagreed by more than one count on 44 % of pixels before and 1.5 % after, and on a 512×512 pigskin tissue image on MLX on none of 261,883 pixels after. On the 40 known-truth bi- and tri-exponential images at 1,000 and 10,000 photons per pixel nothing changed, since no amplitude wants to go negative there. This affects `--estimator nnls`, and fits where the Poisson estimator falls back to the projection (a time-varying background or pile-up correction).
- `project.json` and `~/.flimkit/config.json` are written to a temporary file and moved into place, so a crash mid-write no longer leaves a cut-off file. A file that can't be read is copied to `.bak` before FLIMKit carries on, rather than being overwritten on the next save. A `project.json` written by a newer FLIMKit keeps its scans in an older one instead of dropping them all.

### Security
- Session files (`.roi_session.npz`) are opened with `allow_pickle=False`. A crafted session next to a data file could run code when the file was opened. Sessions are saved without Python objects from now on. A session saved by an earlier version stored its fit summary table as Python objects, so that table is now rebuilt from the saved fit summary instead; on 32 sessions from earlier versions the rebuilt table matched the saved one row for row.

## [0.15.0] - 2026-11-07

### Fixed
- The SciPy free-tau loop inside `fit_per_pixel` still weighted the residuals by the observed counts, which 0.14.4 had removed from the numba, CUDA, torch and `_base.py` paths. It runs the tail fit, a time-varying background on the CPU, `FLIMKIT_NUMBA_FREETAU=0`, and from this release a pulse period without flimkit-accelerator-plugin. It now fits the Poisson likelihood. On the same 64 pixels of a synthetic 4 and 0.8 ns train at 20,000 photons each, its medians were 3.89 and 0.76 ns before and 4.01 and 0.79 ns after, against 4.01 and 0.79 ns from the add-on's C kernel, which now agrees with it to 4e-5 ns on every pixel.

### Added
- Low-count reporting. When any lifetime of a two- or three-exponential summed fit is uncertain by more than 10 %, the summary sets `components_resolved` to false and the terminal, the Fit Summary and the ROI result lead with the mean lifetimes and mark the components as not resolved. On 10 known-truth tri-exponential decays thinned to 10<sup>4</sup> and 10<sup>3</sup> photons, the short lifetime was 33 and 76 % off while the intensity-weighted mean lifetime was 0.5 and 1.9 % off, and the check flagged all 10 at both counts.
- `fixed_taus_ns=` on `fit_summed`, and Fix lifetimes from the image fit in the ROI and phasor-cursor fit options, which hold the lifetimes and fit the amplitudes. With lifetimes from the 10<sup>6</sup>-photon fit, the fractions at 10<sup>4</sup> and 10<sup>3</sup> photons were within about 4 points.
- An incomplete-decay term: `--rep-period-ns` (a period in ns, or `auto` to read it from the file), Incomplete decay, pulse period (ns) in Expert Fit Settings, or `rep_period_ns=` on the summed, tail, distribution and per-pixel fits. It adds the decay left over from earlier pulses. When the histogram is shorter than the pulse period it fixes the lifetimes: a synthetic 4 ns decay with a 10 ns histogram of a 12.5 ns period gave 3.90 ns at a reduced chi-squared of 10.4 without it and 3.96 ns at 0.76 with it. When the histogram covers the period, the FFT convolution already wraps the leftover round, so the lifetimes don't change and the amplitudes become per pulse; on rhodamine 6G measured at 19.5 MHz and folded to 78 MHz the lifetime moved by no more than 0.013 ns. Fixed-tau and one-exponential per-pixel fits use a periodic basis on every backend. Free-tau per-pixel fits with a period run in flimkit-accelerator-plugin 0.3.0 (ABI 6), which models the period in C and CUDA, or else in SciPy on the CPU. With a period set, per-pixel fits take the background from the summed fit rather than from the bins before the peak, which hold the end of the previous decay: on a synthetic 4 and 0.8 ns train the old estimate gave 2.9 and 0.54 ns and the summed background gives 3.98 and 0.80 ns. Off by default.
- `rise_chi2_per_bin_pearson`, the Pearson chi-squared per bin over the rising edge and peak, in the summary, the terminal and the Fit Summary. A mismatched IRF shows here before it shows in the tail.
- A warning when a fit with two or more lifetimes finds a component shorter than three times the IRF FWHM with less than 5% of the photons, which is what an IRF mismatch often looks like. It's kept through the bootstrap.
- Documentation on tri-exponential accuracy against other tools, low photon counts, why chi-squared grows with photon count, and checking an instrument calibration with a single-component standard.

### Changed
- The Levenberg-Marquardt polish after differential evolution works on log10 of the lifetimes with ten times the evaluation budget. On the raw parameters it stopped before the bottom of the minimum, which is why a tri-exponential fit landed somewhere different for each seed. On 10 known-truth tri-exponential decays at 10<sup>6</sup> photons fitted with the paired measured IRF, the median errors on the long, mid and short lifetimes go from 0.3, 6.7 and 7.4 % in 0.14.1 to 0.4, 2.1 and 3.3 %, against 0.4, 2.8 and 3.3 % from LAS X. DE now reaches the same deviance as a polish started from the true lifetimes on all 10 decays. At 10<sup>3</sup> photons, where a tri-exponential decay can't be resolved, the components land slightly further from truth than in 0.14.4 (29.1 against 22.4 % median on the synthetic benchmark), and the mean lifetime is unchanged. `fitter_version` goes to 27.
- Summed fits can run differential evolution from several seeds and keep the lowest polished Poisson cost: `--n-starts` and `--seed`, `n_starts=` and `seed=` on `fit_summed` and `fit_summed_tail`, and DE starts in Expert Fit Settings. With the polish fixed every seed reaches the same fit, so the default is one start; twelve gave the same errors at about eight times the run time. The summary gains `n_starts`, `start_costs`, `n_near_best` and `seed`. Bootstrap refits use one start.
- DE updates its population the same way whatever the number of workers, so the same seed gives the same fit on one core or many. Single-core results change slightly, because a single-core fit used to update immediately and a multi-core fit deferred. `fitter_version` goes to 27.

## [0.14.4] - 2026-11-05

### Fixed
- Free-tau per-pixel fits minimised a chi-squared weighted by the observed counts in each bin (Neyman), which pulls the lifetimes off at low counts. They now fit the Poisson likelihood, with weights from the current model and steps accepted on the Poisson deviance, in numba on the CPU and through numba.cuda, in the torch backend, and in the SciPy fallback that MLX, a time-varying background and pile-up in the model use. `fitter_version` goes to 26. On a synthetic bi-exponential at 400 photons per pixel with a truth of 0.5 and 3.0 ns, the SciPy path gave median lifetimes of 0.78 and 3.53 ns and now gives 0.49 and 3.06 ns. On an NVIDIA GPU the numba.cuda fit matches the CPU fit to 6e-13 ns on the same pixels. Fixed-tau fits and summed fits are unchanged.
- flimkit-accelerator-plugin had copied the old weighting into its C and CUDA free-tau kernels. Version 0.2.1 fits the Poisson likelihood too and moves to ABI 5, so a build from before it is refused and the fit runs in FLIMKit instead. Rerun its `build.py --install` after updating.

## [0.14.3] - 2026-11-01

### Added
- Batch tiled ROI fit and Batch single FOV fit in the guided terminal UI, and as `tileBatchFit` and `fovBatchFit` in `flimkit.batch_cli` with flags for scripts. Each one loops over a folder of `.xlif` files or FLIM files, writes one output folder per item and a summary CSV, and carries on past an item that fails. They ask for the tau weighting, the tau and intensity display ranges, registration and the expert fit settings. The single FOV batch has been run on one real PTU. The tile batch has only run with mocked fits.
- The wavelet phasor filter has settings in the phasor panel: the wavelet (db4, db2, db8, haar, sym4 or coif1), the decomposition level from 1 to 6, and soft or hard thresholding. They're saved in `<file>_phasor.npz` and used again by the phasor export. A session saved by an earlier version loads with db4, level 1 and soft, which is what the filter always used, so no saved result changes.

### Changed
- The GUI batch ROI and FOV fits call the same code as the CLI, `batch_cli.fitRoi` and `fitFov`, where the GUI had its own loop. The two now give the same tau images, with the same lifetime smoothing, gamma and summary keys. The batch CSV is rewritten after each item with the union of the columns, so an error row no longer breaks the rows after it.

## [0.14.2] - 2026-10-21

### Changed
- Fixed-tau per-pixel fits with two or more components estimate the amplitudes by Poisson maximum likelihood with a fitted constant offset, where they used to subtract a background estimate, project onto the basis and clamp negatives at zero. `fitter_version` goes to 25. On a Leica R 142 tile at about 13 photons per pixel the amplitudes correlate with LAS X at 0.99 or better, against 0.54 to 0.86 for the earlier projection, with the same lifetimes and the same IRF in both. On one bi- and one tri-exponential synthetic file thinned to 15 photons per pixel the fraction error is lower for four of the five components. The fitted photon total equals the measured total by construction, so it is not evidence.
- The earlier projection is still there: tick Earlier projection for fixed tau in Expert Settings, or pass `--estimator nnls`. The tail fit, free-tau fits, the time-varying background, a modelled background and pile-up correction keep the projection and say so when they are used.
- A fit backend can take the Poisson fixed-tau fit by listing `poisson` in an `estimators` attribute, and FLIMKit asks it first. flimkit-accelerator-plugin does from ABI 4, in C and in CUDA, so rerun its `build.py` after updating. A backend that does not list `poisson`, such as an older build of that add-on, is passed over for fixed-tau fits, and the Poisson fit runs in numba on the CPU. With `nnls` selected, every backend sees fixed-tau fits as before.
- The IRF selector is one dropdown with the same eight choices, where it used to be eight radio buttons. Setting the method from code, as a project restore does, now updates the dropdown and the path row together. No fitted number changes.

## [0.14.0] - 2026-10-12

### Added
- Free-tau per-pixel fits can be accelerated considerably by [flimkit-accelerator-plugin](https://github.com/FLIMKit/flimkit-accelerator-plugin), an optional add-on with C and CUDA fit backends. FLIMKit does not need it; without it the numba fit runs. The documentation says so under the per-pixel fit and under Fit backends.
- `@fit_backend`, a plugin hook for per-pixel fit backends, so the fits can run on a plugin's own C or CUDA code. A plugin backend can cover only some fits, and anything it declines goes to the built-in GPU backend it displaced, then to the CPU. Plugin backends are tried before the built-in ones, and for free-τ fits before numba. `FLIMKIT_FIT_BACKEND` picks one by name, or `cpu` for none. [flimkit-accelerator-plugin](https://github.com/FLIMKit/flimkit-accelerator-plugin) is a worked C example loaded through ctypes, with a `build.py` that compiles and installs it. Existing v1 plugins are unaffected.
- Export all, under Apply fit settings in the project list. It turns on once two or more single FOV files in the project have a fit, and exports each of them with the export dialog's image, scale bar, colour bar, ROI and format options, using each file's own saved display settings and ROIs. It can also write each file's ROIs as GeoJSON and its fit summary table as a `.txt`.
- `update.py` updates a clone: it fast-forwards to the latest code, reruns `install.py`, and reinstalls a separate installed copy of flimkit from the clone so the stale one isn't imported. It stops without changing anything when there are uncommitted changes or local commits.
- Help > Check for Updates in the compiled app offers to download and install a newer build from GitHub, and restarts into it. A release is offered the latest release and FLIMKitDEV the latest dev build. The old copy stays until the new one is in place.
- `update.py` rebuilds an app built into `dist/` after it pulls, and `--app-path` copies the new build over the app you open. `--release` and `--dev-release` replace an app with the latest build from GitHub without touching the clone.
- Phasor plot and cursor image as PNG, in Export Images and Export all. It writes `<scan>_phasor.png`, the phasor histogram on the semicircle with the cursors, and `<scan>_phasor_image.png`, the image coloured by cursor, both with a legend giving each cursor's pixel count and median τφ. They are drawn from the file's saved phasor session, so a file needs to have been through Phasor Analysis first.
- Setting up a Python environment, in the installation docs and the README: conda and uv, and what separates them.
- Standard errors on every summed fit: a 1σ error for each lifetime, amplitude and fraction, both mean lifetimes, the IRF shift and the background, plus the correlation between lifetimes. They show as ± rows in the Fit Summary and in the terminal output. A lifetime with more than 10% error, or two lifetimes correlated beyond |r| = 0.95, gets a ⚠ row. The fitted values don't change.
- Bootstrap errors, on by default in the GUI, `fit_cli.py` and the guided terminal UI for single FOV, stitched and ROI fits. The summed decay is refitted 25 times on Poisson-resampled copies, and the spread of the lifetimes is reported as a second ± with a 16th to 84th percentile range. For 3-exponential fits the curvature errors can be several times too small, and the bootstrap catches that: on one synthetic decay τ2 went from ±5.8% to ±24%, against 51% measured over repeated noise. Expert Settings turns it off or changes the number of resamples, and `fit_cli.py --bootstrap 0` does the same. It adds about 35 s to a 1-exponential fit and a minute to a 3-exponential one. From Python it is off unless `bootstrap=` is passed.

### Changed
- Free-tau per-pixel fits on a CUDA or ROCm card through the torch backend run a batched Levenberg-Marquardt on the device instead of a thread pool over scipy, which held the GIL and left the card idle. On an NVIDIA GPU on a Linux machine that route used to cost 55 seconds against not asking for the GPU at all, 125.9 s against 70.4 s for the same answer. The fit is float64 and follows the same trial sequence as the numba kernel, matching it to 0.0000 ps on 4,096 pixels through torch on the CPU. A time-varying background, pile-up folded into the model, and MPS, which has no float64, keep the scipy loop. MLX keeps it too.
- Free-tau per-pixel fits run in numba instead of calling scipy once per pixel: on the CPU everywhere, and on an NVIDIA GPU through numba.cuda when numba-cuda is installed. On real data they run 140-150x faster than scipy on an M4 Mac, tie scipy's residual on about 85% of pixels and are lower on more of the rest, and put the intensity-weighted lifetime a median 0.3-0.7 ps from it. A 4-thread Windows PC with a smaller NVIDIA GPU fits 3-component TMA pixels at 76 us/px on the GPU against 274 on its CPU. GPU launches are kept short enough for the Windows display watchdog. The tail model, a time-varying background, pile-up in the model and more than three components keep scipy, as do FLIMKIT_NUMBA_FREETAU=0 or a numba that will not load; FLIMKIT_NUMBA_CUDA=0 keeps the fit on the CPU. install.py, requirements.txt (except on macOS) and a new cuda extra install numba-cuda[cu12], which brings the NVVM compiler numba needs on the GPU. The fit asks numba for its workqueue threading layer unless NUMBA_THREADING_LAYER is set, because numba's OpenMP layer aborts the process with OMP: Error #15 once PyTorch has loaded its own OpenMP runtime; the two layers fit 8,192 pixels in the same time. fitter_version goes to 24.
- New work goes to a `dev` branch, which is merged into `main` for each release. FLIMKitDEV is built from pushes to `dev` now, not `main`, and a push to `main` builds nothing until its version tag. Tests run on both branches, and the PyPI workflow refuses to run from `dev`.
- A pull request into `main` fails a `from-dev` check unless it comes from `dev`.
- A push to `dev` cancels the dev build still running from the push before it. Two builds on the same day both replace that day's `dev-` release, and the one that finished last won, which could leave the older code under today's date. Release tag builds are never cancelled.
- A dev build names itself FLIMKitDEV while it runs: the window title reads `FLIMKitDEV 0.13.8+dev.2026.09.28` and the About box says the same. The app is built under that name too, so the macOS menu bar and Dock show it, where before the bundle was only renamed after the build and still called itself FLIMKit inside. A release reads `FLIMKit 0.13.8`.

### Fixed
- Stitched and batch ROI fits paired each tile's amplitudes with the wrong lifetimes whenever the summed fit returned its lifetimes in a different order from the summary, which sorts them longest first. The per-component a1..aN and tau1..tauN maps, the component RGB TIFF, the amplitude fractions and the ROI tau_mean_amp_global built from them were wrong; on one TMA core the ROI mean read 3.83 ns where the per-pixel maps give 2.08 ns. The per-pixel tau_mean_amp and tau_mean_int maps were right. Each pixel now keeps its own lifetimes with their amplitudes, so free-tau and one-component tiles also keep per-pixel lifetimes. Present since 15 March 2026.
- Free-tau per-pixel fits on the CPU used the wrong IRF whenever the IRF had a fitted tail and the background was fitted, which covers the default Gaussian IRF and the estimated and LAS X export IRFs. The per-pixel model read the background as the IRF tail amplitude and the tail amplitude as its lifetime, so the tail was dropped. On a two-component fit of a real field the intensity-weighted lifetime came out about 1 ns long, against 2 to 7 ps once fixed. The GPU backends, the machine IRF, a measured IRF, one-component fits, fixed-tau fits and summed fits were not affected. fitter_version goes to 23.
- Reset Defaults in Expert Settings now clears Pile-up in the model and Background in the model, which it used to leave ticked.
- The compiled app's update check never looked up the latest release, because it only did so from inside a git checkout, and the app never runs in one. It now checks GitHub directly.

## [0.13.8] - 2026-09-28

### Added
- Save colour scale bar as a separate PNG, in the export dialog. It writes `<scan>_lifetime_colorbar.png` and `<scan>_intensity_colorbar.png` with the same range, gamma and colormap as the preview.
- Development builds. A push to `main` that touches the code builds FLIMKitDEV for macOS, Windows and Linux and publishes it as a GitHub pre-release tagged `dev-YYYY.MM.DD`, versioned as the last release plus the date. Nothing goes to PyPI, the update check ignores it, and `publish.yml` refuses a pre-release.
- Every release, dev builds included, carries the documentation as a PDF built from `Docs/documentation.md` at that commit, so each version has its own docs. `Docs/build_pdf.py` builds it locally.

### Changed
- `fitter_version` goes to 22. Fits that use a `.photons` IRF with data at other than 256 bins give different numbers, because the IRF was the wrong width before. Fits with any other IRF are unchanged.

### Fixed
- PNG export ignored the FOV display settings for the lifetime map and always drew it in viridis over its full range. It now uses the preview's min, max, gamma and colormap, and the lifetime map the preview shows, so the τ weighting matches too.
- The µm scale bar never appeared on PTU exports, and OME-TIFF exports carried no pixel size. The export read the tag `ImgHdr_PixRes` and multiplied it by 10⁶ as if it were in metres. PTU files carry `ImgHdr_PixResol`, in µm. `Ado_1.ptu` reads 0.189 µm now. When a file really has no pixel size the export says so at the end instead of only in the log.
- Exporting a fit that was reopened from its session named the files `results_*`, because the scan name came only from the form's PTU box. It falls back to the PTU the preview shows, so they are named after the scan again.
- The TIFFs written by a fit carry the pixel size as well: the FOV maps from `fit_cli.py`, the batch, z-stack and timelapse maps, the stitched intensity, and the tile-fit and stitch-and-fit maps. Maps fitted with binning get the binned pixel size, so a 4 x 4 binned map of a 0.651 µm scan reads 2.605 µm. They used to carry none, so Fiji opened them in pixels.
- The preview's lifetime colour bar labelled its ends with the data minimum and maximum when the range was left on auto, while the map itself is stretched over the 2nd to 98th percentile. The labels now show the range actually used, and follow gamma.
- Reopening a saved fit, from Load fitted data or by clicking a fitted file in a project, drew the decay and the fitted curve but left the residual plot empty. The residuals come from the saved decay and curve, and when a session has no fitted curve it is rebuilt from the saved lifetimes, amplitudes, IRF shift and width and background. Rebuilt against a saved curve, the difference was 3.5e-16 of the peak.
- A `.photons` IRF is binned on the data's grid. The IRF file was opened with the reader's default of 256 bins and padded to the data's bin count, so with data at 1024 bins the IRF came out 4x too narrow and nothing complained. It is read with the data's bin count and period now, and an IRF whose bin width differs from the data's by more than 0.1% raises instead of being padded.
- A project folder listed its own `project.json` as a scan, because every `.json` in the folder was taken for a FLIM LABS file. Files in a project are now checked the same way File > Open checks them, so only real FLIM LABS JSON is listed, and a stale entry left in an existing `project.json` is dropped when the project opens.

## [0.13.7] - 2026-09-28

### Fixed
- Fit ROI Decay saves its result to the session file as soon as the fit finishes. It wrote τ_mean, the component lifetimes and amplitudes, and χ²_r into the region's statistics but never saved them, so they were lost if FLIMKit closed before something else wrote the session, although the docs said they were saved automatically.

### Changed
- The guide says what Fit ROI Decay re-fits: every photon inside the outline at full resolution, with the IRF from the last FOV fit. The FOV fit's binning, photon threshold and background mask don't apply to it, and the FOV fit is left as it was.
- The guide explains the figures a fit saves: what each panel of the summed fit shows, why its χ² differs from the one in the preview, how the pixel maps are scaled, and that the lifetime histogram is intensity-weighted while the preview map is amplitude-weighted.
- Home folder paths are blurred out of the guide and plugin screenshots.
- The QuPath extension installs from its catalog in `Extensions > Manage extensions`, which offers each new release. Copying the jar in by hand is the fallback.
- The Docker build files and `docker.yml` are gone from this repository. The images have been built in [flimkit-docker](https://github.com/FLIMKit/flimkit-docker) since 16 September, and the leftover workflow still fired on version tags, set to push the old images over the new ones. A release now asks flimkit-docker to build that version, once a `FLIMKIT_DOCKER_DISPATCH_TOKEN` secret is set; without it the images wait for the weekly build.

## [0.13.6] - 2026-09-26

### Added
- Apply fit settings, under the project list. Fit one file the way you want it, press the button, tick the other files in the project, and each is fitted with the same model, components, IRF method, fit window, masking, corrections and expert settings, then saved with the same FLIM display range, gamma, colormap and τ weighting, and the same intensity range and colormap. The settings come from the fitted file's saved session, so what is copied is what that file was actually fitted with even if the form has been touched since. ROIs are not copied, since they belong to one field of view. A file whose IRF comes from a LAS X export uses its own export, and its output is named after itself. Single FOV files only for now; tile scans and z-stacks are left out of the list.
- Intensity display controls next to the FLIM ones: a minimum, a maximum, Auto, and a colormap (inferno, gray, magma, viridis, hot, bone, cividis, plasma). Blank keeps what it always did, 0 to the 99th percentile in inferno. The intensity image was drawn that way in five places with nothing to change it; they now share one routine, which the PNG export uses too, and the settings are saved in the session beside the FLIM ones.
- Nine more FLIM colormaps: turbo, jet, rainbow, spectral, plasma, inferno, magma, cividis and coolwarm.
- A default machine IRF in File > Preferences > Files. Pick an `.npy` anywhere, a shared drive or one per microscope, and it is used by every form and by the terminal tools. It is kept in `~/.flimkit/config.json`, so it survives a restart, and saving it updates the open forms at once. Save checks the file loads first, and a file that later goes missing is reported in the log and the built-in IRF is used instead.
- A step-by-step guide in the documentation. It works through `Ado_1.ptu` from loading the file to exporting the maps, explains every option on the way, then covers the phasor, a project folder, a z-stack, the tile stitching form, and every file FLIMKit reads and writes. The screenshots are in `Docs/images/guide/`.
- A page in the documentation for each add-on: the FLIMKit bridge, QuPath, Fiji, the z-stack explorer, the web UI and MuFLE unmixing, with what it adds, how to install it and screenshots of it running. Two more pages cover writing your own plugin, worked through the two examples in `examples/plugins/`, and troubleshooting one that does not load. The screenshots are in `Docs/images/plugins/`.

### Changed
- `fitter_version` goes to 21. Z-stack and timelapse fits that use a fit window, exclusion bands, an IRF shift bound or binning now apply them, so their numbers differ from the same settings under 20. Fits with the defaults are unchanged.

### Fixed
- hsv and twilight no longer wrap round. Both are cyclic: hsv ends on the red it starts on, and twilight ends on exactly its starting colour, so the shortest and longest lifetimes in a map looked the same. Only the stretch of each that does not come back round is used now, and sessions saved with those names still load.
- Loading a session left the FLIM range boxes blank, so pressing Update afterwards reset a saved range to auto. The boxes are filled from the session now.
- Loading a file in Phasor mode saved a fresh `<file>_phasor.npz` over the existing one, with no cursors, before anything was restored. It now puts the saved cursors and filter back on the freshly computed phasor and only then saves, the same way a fit session comes back. A session that can't be read, or that belongs to an image of a different size, is left alone.
- Phasor sessions lost polygon cursors. Only ellipse centres were written, so a polygon made the save fail. Polygons are saved with their vertices now. Sessions also record the filter and keep the unfiltered G and S, where they used to store the filtered values as if they were raw, so applying a filter to a reopened session filtered it twice. Sessions saved before this still load.
- The z-stack and timelapse fits ignored the fit window, the exclusion bands, the IRF shift bound and the binning. The GUI didn't pass them on from Expert Settings while showing "Custom expert settings active", and `fit_zstack` and `fit_timelapse` didn't read them, so `--exclude-ns` did nothing on those routes either. All four are applied now and both CLIs take `--binning`. With the defaults nothing changes.
- The ROI action buttons, Fit ROI Decay among them, were pushed out of sight when the panel was short, because the spare room went to the button row instead of the region list. The list shrinks now.
- OME-TIFF export rescaled the intensity to 16 bits against its own maximum, so the photon counts were lost, and filled unfitted lifetime pixels with 0 ns. Intensity is written as 32-bit counts and unfitted lifetimes as NaN, with the pixel size in the OME metadata when there is one. PNG and OME-TIFF exports are named after the scan, as OME-Zarr already was, so exporting several files into one folder no longer overwrites them.
- The wavelet phasor filter showed a size box it doesn't use. It's hidden for wavelet now.
- Phasor filters registered by a plugin never appeared in Phasor Analysis. The filter list was fixed at none, gaussian, median and wavelet, although sessions, the bridge and QuPath already accepted plugin filters. The list now includes them, and shows the sigma or size box when the plugin's filter takes one.
- The lifetime bounds were labelled "Fit window (ns)", the name Expert Settings uses for the part of the decay that is fitted. They're labelled "τ bounds (ns)" now.
- Saving Preferences reported `~/.flimkit/config.yaml`, which is not where they go. It names `config.json` now.
- The fit log printed the channel that was asked for rather than the one read. A single-channel PTU asked for channel 1 reads its only channel, 0, and the log says so.

## [0.13.5] - 2026-09-15

### Changed
- The Docker images serve FLIMKit through the web UI instead of streaming the desktop over noVNC. Port 14500 opens the `flimkit-web-ui` page, which drives the same Tk window running on the virtual display, so the address a TrueNAS app already points at does not change. `FLIMKIT_PASSWORD` protects the web UI with HTTP Basic authentication, user `flimkit`, as well as the desktop view. The desktop is still there for the windows the web UI does not cover, behind `FLIMKIT_DESKTOP=1` on port 14501, and raw VNC on 5900 is no longer published because websockify was its only client. The images have a health check against `/healthz`.
- `docker-compose.yaml` mounts the config folder at `/root/.flimkit`, which is where FLIMKit reads its config. It was mounted at `/config` with `FLIMKIT_CONFIG_DIR` and `FLIMKIT_DATA_DIR` set, and nothing reads either variable, so settings were lost whenever the container was recreated. Its `build:` also pointed at `docker/`, which has no `requirements.txt`, and now builds from the repository root.

## [0.13.4] - 2026-09-07

### Fixed
- The desktop GUI opens on a Tk 9 interpreter when the Sun Valley theme will not load. 0.13.2 made the window fall back to a plain one rather than dying, and on Tk 8.6 it does. On Tk 9 it segfaulted instead, inside `showRootWindow`, before anything was drawn. Tk 9 on macOS queues an idle handler when a root window is created and does not cancel it when that root is destroyed, so the fallback, which threw the themed root away and built a second one, crashed on the first `update_idletasks` the interface reached. The fallback now reuses the root the themed attempt had already built, with its children cleared, because only the theme had failed and the window itself was sound. The same destroy and rebuild sat on the path taken when the tkdnd library will not load, and is gone from there too. This is only reachable on a fresh install, because it needs a Python whose Tk is 9.0 and a `TKinterModernThemes` that cannot source its theme on it.

## [0.13.3] - 2026-09-01

### Added
- OME-Zarr as a third choice in Export Images, next to PNG and OME-TIFF. It writes one store, named after the scan, holding a single `(c, y, x)` float32 array, with every map you ticked as a named channel, so intensity and lifetime come out as two channels of one image rather than as two files. The pixel size and the summed-fit summary go into the store metadata under the `flimkit` key, so the numbers travel with the image, and exporting several fields of view into one folder leaves one store per field rather than overwriting. Chunks are compressed with Blosc/zstd, which is the point of the format here: a 512 square float32 intensity and lifetime pair comes to about a third of the two uncompressed OME-TIFFs. The layout is OME-NGFF 0.4 on a Zarr v2 store, which is the version the readers in Fiji, napari and QuPath are written against. The store validates against the `ome-zarr-models` 0.4 schema and reads back through the reference `ome-zarr` reader with its channel names and axes intact, but I have not opened one in those three applications. Zarr is a base dependency rather than an extra, so the pip install and the compiled application both carry it.

### Changed
- The installation instructions lead with the compiled application rather than with pip, in the README and in the documentation. A facility manager looked at the pip route and gave up before starting, which is a fair reaction from someone who has not installed Python and does not use a terminal. `FLIMKit-windows.zip`, `FLIMKit-macos.zip` and `FLIMKit-linux.zip` have been attached to every release for some time and need none of that, but the line saying so sat at the bottom of the section in parentheses.

## [0.13.2] - 2026-08-21

### Fixed
- FLIMKit starts on a Tk 9 interpreter. The Windows python.org build of 3.14 ships Tk 9.0 where the macOS build still ships 8.6, and two GUI dependencies are built for Tcl 8.6 only: `tkinterdnd2` 0.4.3 cannot load its `tkdnd` binary, and `TKinterModernThemes` cannot source the Sun Valley theme, so `set_theme` is never defined. Either one killed the launch outright. `tkinterdnd2` moves to 0.6.2 or newer, which carries `tkdnd` 2.10.1 and loads on Tk 8.6.15 and 9.0.4 alike, and `sv-ttk` is a new GUI dependency because it is the maintained home of the same Sun Valley theme and works on both.
- The GUI falls back rather than dying when a theme or a Tcl package fails at run time. It chose its path from whether the imports succeeded, but both libraries import cleanly and then fail inside Tcl, so nothing caught it. The themed window is now attempted and a `TclError` drops through to the plain path, which tries `sv_ttk` before the stock themes and prefers the platform-native one, `vista` on Windows and `aqua` on macOS, over `clam`. Drag and drop turning itself off no longer stops the window opening. What was turned off and why is printed before the interface takes over stdout.

## [0.13.1] - 2026-08-21

### Added
- Stitching says how big the photon cube is, where it is going and how long the allocation took. A 124 tile mosaic at 512 square comes to a 5581 square canvas, which is 57.2 GB at 459 bins, and the line before it was `Allocating arrays...` with nothing after it until every tile had been read.
- A warning when the output drive cannot make sparse files. exFAT and FAT cannot, so the whole cube is physically written before the first tile is read: 57.2 GB at 0.57 GB/s on a USB drive here, against 0.75s on APFS where the file is sparse. The check writes a 64 MB probe and reads `st_blocks`, so it costs nothing.

### Changed
- `flimkit[cellpose]` installs Cellpose. The extra was only called `segmentation`, so asking for it by the package's own name got a pip warning and no Cellpose. Both names work now.
- The documentation said windowed per-pixel fitting runs on the CPU and that the GPU backends have no window support. They have had it since 0.10.1: all four per-pixel kernels take `fit_idx` and restrict themselves to it.
- The documentation said `--free-tau-perpixel` with two or more components uses batched Adam on the GPU. It does not. The backend prepares the batch and then runs SciPy per pixel on the CPU, which is why a GPU buys almost nothing there: 436.7s against 460.7s for 16,384 pixels on a smaller NVIDIA GPU, where the fixed-tau kernel is 9x and the distribution scan 22x on the same card.
- `FLIMKIT_GPU_BLOCK_BYTES` is documented. It has never appeared in the user documentation, and the 32 MB CUDA default is now stated as what it is: a figure measured on one NVIDIA GPU that does not generalise. A smaller one shows no cliff at all and is about 10 per cent slower at 32 MB than at 256 MB. Every budget returns identical lifetimes, so the choice is speed only.
- The QuPath Bridge section says which pipeline writes the photon cube. `Pipeline` had no explanation, so `stitch_fit` looked like the obvious choice when it is the expensive one: it writes the whole canvas of raw photons to disk before fitting anything, 57 GB for a 124 tile mosaic, while `tile_fit` fits each tile and assembles the maps.
- The QuPath Bridge section asked for FLIMKit 0.12.0 or newer. Pile-up in the model needs 0.13.0, and the bridge scales the sync count for a region fit on the strength of it.
- The QuPath bridge documentation names `flimkit-bridge`. The section said the bridge starts with FLIMKit and that it can also run without the window, without ever giving the command, so the only documented route was through the desktop app. `flimkit` opens a window and `flimkit-bridge` does not, which is now said in as many words.

## [0.13.0] - 2026-08-21

### Added
- `bg_in_model` fits the background as a term in the model instead of subtracting an estimate before projecting, on the one-exponential scan and the fixed-tau path. The one-exponential case centres the data and the basis, since projecting out a constant is mean subtraction; the fixed-tau case adds a column of ones to the NNLS design, which is what the time-varying background path already did. The two routes are biased in opposite directions rather than one being better: subtracting reads low, modelling reads high, and modelling degrades sharply when the window holds fewer than about five lifetimes, because the offset and the unresolved tail trade off. Measured on a known 2.4 ns decay with 40 counts per bin of background: -0.02 ns subtracting against +0.05 ns modelling over 5.4 lifetimes, and -0.12 ns against +0.29 ns over 3.2. The default does not change. `--bg-in-model` on the CLI and both interactive parsers, and a checkbox in Expert Fit Settings. It runs on the CPU, and says so when a GPU backend is available.
- The pile-up route is selectable rather than being a Python keyword. `--pileup-in-model` on `fit_cli.py` and on both interactive parsers, and a checkbox in Expert Fit Settings, which is where a switch with prerequisites belongs. It sits next to free tau per pixel, since it needs one. Ticking it alongside the Coates checkbox is refused at fit time with a message naming both.
- `pileup_in_model` on `fit_per_pixel`, which folds pile-up into the fitted model rather than rescaling the measured decay. `fit_summed` has taken `n_sync` for this since 0.9.17; the per-pixel path never passed it through. Correcting the data has to divide each bin by a factor built from the bins before it, which is numerically awkward and leaves the result neither Poisson nor independent bin to bin, so Patting and Wahl, and Isbaner and colleagues, both put the effect in the model instead. It needs a free-tau reconvolution fit with two or more components, and is refused elsewhere: the one-exponential and fixed-tau paths project onto a precomputed basis, and pile-up is not linear in the amplitudes. Asking for it alongside `correct_pileup` is refused too. On a known-truth bi-exponential the two routes now agree to 0.0003 ns, so it is an alternative rather than an improvement, and the data is left alone.

### Changed
- `gpu_benchmark.py` covers every per-pixel GPU kernel rather than the one-exponential grid scan alone. It times `batch_fixed_tau`, `batch_free_tau_fit` and `batch_dist_scan_unimodal` against the CPU and reports the worst disagreement between the two paths, sweeps the field from 256 to 1024 square so the 1.93 GB case that used to be refused is actually measured, and sweeps `FLIMKIT_GPU_BLOCK_BYTES` and reports how many pixels the budget changed and by how much. `--sides` and `--skip` pick what runs, a size the GPU cannot take is reported and skipped rather than ending the run, and the primary field is not built when nothing needs it.
- Free-tau per-pixel fitting on a GPU backend no longer runs its scipy fits through a thread pool. The pool was sized to the core count and every fit holds the GIL, so it only added contention: on a Linux machine with an NVIDIA GPU and 24 cores, one worker took 8.28s and 48 workers took 15.56s on the same 2304 pixels, with the answers identical at every thread count. A plain loop now runs them, which makes the GPU route 1.9x faster and slightly faster than the CPU path it was losing to. No fitted number changes.
- Per-pixel chi-squared is computed in float32. A profile of a 512 square fit put `_scatter_1exp` at 45 per cent of the run and `chi2_terms` alone at 34 per cent, because it forced both the data and the model to float64 and built a 962 MB intermediate where 481 MB would do. The fit goes from 2.02 s to 1.50 s, and the whole test suite from 280 s to 155 s. Measured over 65,536 pixels the worst relative difference is 1.6e-07 on the chi-squared numerator and 3.4e-07 on the calibrated value, with the validity masks identical. `chi2_terms` still defaults to float64, so the summed fits are untouched; only the per-pixel scatter asks for float32.
- The GPU block budget is per backend rather than one constant, and CUDA and ROCm drop from 256 MB to 32 MB. Measured on an NVIDIA GPU, the budget sets a cliff between 32 and 64 MB that costs a flat 2x at every field size: 15.7s against 33.5s on a 2048 square field, with peak device memory 0.09 GB against 0.63 GB. The card has 6 MB of L2, so the fast region is where the basis and a block stay resident. MLX does not share the behaviour and keeps 256 MB. The budget is now also clamped to half of free device memory, which is the ceiling a small card needs and one nothing previously provided, since no part of the GPU code queried the card at all. `FLIMKIT_GPU_BLOCK_BYTES` still overrides the default and is still clamped.
- The publish workflow no longer has a TestPyPI job. The pending publisher for it was never set up on test.pypi.org, so every dry run failed on `invalid-publisher`.

### Fixed
- Free-tau per-pixel fits carry the lifetimes in nanoseconds rather than seconds. The parameter vector held lifetimes around 1e-9 next to amplitudes around 1e2, nine orders apart, and SciPy's trust region solver stalled on it: on a heavily piled-up decay it stopped after 11 function evaluations at a cost of 81 where 21 evaluations reach 43. Against a known-truth bi-exponential the error roughly halves, RMSE 0.0873 ns to 0.0415 ns at 60,000 photons and 0.2110 ns to 0.1520 ns at 6,000. Two things that had looked like separate problems went away with it: the CPU and GPU paths now return identical lifetimes, where they used to differ by 0.037 ns at low photon counts, and CUDA and Metal agree to every digit reported. Every free-tau per-pixel lifetime moves slightly, which is the other half of `fitter_version` 20.
- Pile-up correction was silently discarded on the free-tau per-pixel path. All three sites, `fitters.py` on the CPU and both GPU backends, computed a background-subtracted decay, ran Coates on it, and then fitted the raw decay instead. Turning `correct_pileup` on changed nothing: measured on a 48 square field at 500, 1200 and 4000 sync pulses per pixel, the free-tau lifetimes came back identical to the last bit, while `batch_grid_scan_1exp` and `batch_fixed_tau` moved by up to 1.61 ns and 0.78 ns over the same range.
- Coates now runs on the raw decay and the background is estimated from the corrected version, which is the order the effect happens in: dead time acts on every photon reaching the detector, background included. The residual weights stay on the measured counts, because Coates rescales bins by a factor that depends on earlier bins, so its output is neither Poisson nor independent bin to bin and weighting by it would claim precision the measurement does not have. Free-tau keeps carrying the background as a term in the model rather than subtracting it, which is what SPCImage and SymPhoTime both do. `fitter_version` moves to 20; only fits with `correct_pileup` on are affected.

### Security
- The `test` extra asked for `pytest==9.0.2`, which CVE-2025-71176 covers. It now asks for 9.1.0 or newer. A hard pin in an extra was wrong regardless, since it fights whatever the environment already has.


## [0.12.0] - 2026-08-19

### Added
- FLIMKit is on PyPI. `pip install flimkit` gets the readers, the fitting, phasors, stitching and the terminal CLI, and installs no Tkinter packages, so it works on a server or in a container with no display. The desktop window is `flimkit[gui]`, GPU fitting is `flimkit[torch]` or `flimkit[mlx]`, and the rest are `notebook`, `segmentation`, `test` and `all`. Extras combine, and the combinations are listed under Installation. On Linux the PyPI PyTorch wheel brings the CUDA runtime with it, so `flimkit[torch]` is all an NVIDIA machine needs; Windows CUDA and AMD ROCm still want `install.py`, because a wheel from PyTorch's own index is not something pip metadata can ask for.
- `flimkit` as a command, from `flimkit/cli.py`. A pip install previously had no entry point at all, since `main.py` sits at the repository root and is not part of the package.
- Leica `.xlef` projects are read for tile positions. An `.xlef` carries none of its own, it indexes the `.xlif` files that do, so it now resolves to the acquisition you name and hands off to the existing parser. Naming an acquisition that is not in the project lists the ones that are.
- `gpu_benchmark.py`, which reports per-pixel timings, lifetime resolution and the chi-squared kernel on whatever machine it is run on, including CUDA and ROCm.

### Changed
- Per-pixel fitting on the GPU works in pixel blocks. Both backends built three float32 copies of the whole stack before fitting, so anything over a gigabyte was refused and sent to the CPU with a warning. A 1024 square field at 529 bins is 1.11 GB, so a full frame never reached the GPU; it now runs there in 7.8s against 25.2s on the CPU, at about 3 GB peak. CUDA, ROCm and MPS are subclasses of the PyTorch backend and are carried along by the same change.
- The per-pixel tau grid goes from 200 points to 1600. When no bounds are given the grid spans tau/20 to tau times 20 capped at 45 ns, a 354-fold range, so 200 points put the steps at 3% and biased the answer rather than only coarsening it. Against six known-truth synthetic files the mean error falls from 0.021 ns to 0.008 ns, and the median converges by 1600. Per-pixel lifetimes will differ slightly from earlier versions, which is why `fitter_version` moves to 19. `FLIMKIT_TAU_GRID_POINTS` overrides it.
- Per-pixel fitting is roughly twice as fast beyond the GPU change. The background estimate was a Python loop calling `estimate_bg` once per pixel and is now one vectorised median per distinct pre-peak length, 3.11s to 0.12s on 262,144 pixels. The scatter computed the chi-squared numerator and then had `calibrated_chi2` compute the same numerator again over two full copies; both variants now share it.
- `pytest` is no longer a runtime dependency. Installing FLIMKit installed pytest 9.

### Fixed
- A format registered by a plugin was invisible outside the GUI. `ensure_loaded()` ran from `UI/gui.py` and `main.py` and nowhere else, so `fit_cli.py`, `phasor_cli.py` and any script using FLIMKit as a library never saw it. The format lookup loads plugins now, which is the one place that reads the registry.
- Cancelling a tile fit stopped working the moment the fitting finished. `stitch.py` checked the cancel event in eleven places and `assemble.py` in none, so a cancel sent during canvas assembly or saving was ignored and the job ran to completion.

## [0.11.0] - 2026-08-15

### Added
- Plugins can run code at startup. `@startup(id, order)` registers a callback that runs with the app once the window is built, so an add-on that has to be doing something from launch, such as a server, no longer has to wait for someone to pick a menu item. A startup that raises is reported on the console and the rest still run, so one broken add-on cannot stop FLIMKit opening. Callbacks run on the UI thread, so anything long-lived belongs on a thread the callback starts and returns from.
- Plugins can add buttons to the ROI panel. `@panel_button(id, label, panel, order)` puts a button in the panel's action grid, for actions that belong beside the ROI controls rather than in a menu. `panel` accepts `roi`, and an unknown panel is refused at registration rather than ignored. The callback receives the same app object a `@tool` callback does.
- A bridge to QuPath, documented under QuPath Bridge. FLIMKit serves its intensity and lifetime images and its ROIs over a loopback HTTP connection, and QuPath reads and writes them directly instead of going through exported files. It runs inside a live QuPath session, so it works with the image you have open, and it can put the FLIMKit images into the open project to sit beside a brightfield image in the viewer.

### Fixed
- Freehand ROIs whose outline crosses itself no longer export as self-intersecting GeoJSON polygons. RFC 7946 does not allow a ring to cross itself, so anything backed by JTS or GEOS refused them; QuPath rejected an entire FeatureCollection because one region in it was invalid. Such a ring is now repaired to its outer boundary and the feature carries `repaired: self-intersecting`. Rings that were already valid are exported unchanged. Three of five hand-drawn regions in a real session were affected. This needed a geometry library, so `shapely` is a new dependency.

## [0.10.1] - 2026-08-14

### Added
- Public plugin bindings for fitted intensity and lifetime images and for GeoJSON ROI import and export. `get_current_images` returns 2D image copies with `photons` and `ns` units in separate namespaces; raw per-pixel decay histograms remain outside this binding. `export_rois_geojson` and `import_rois_geojson` hide private GUI fields, refresh ROI views after import and safely marshal background plugin calls to the GUI thread.
- Add-ons can be installed into the compiled app as a wheel. A `.whl` or `.zip` dropped into `~/.flimkit/plugins`, or named in `plugins.paths` or `FLIMKIT_PLUGIN_PATH`, goes on the import path before the entry point scan, so a packaged add-on registers exactly as a `pip install` would. That is the only route into the frozen builds, which have no `pip`. The wheel has to be pure Python, tagged `py3-none-any`, and its dependencies have to be ones FLIMKit already bundles; a platform wheel is refused with that reason rather than failing later inside an import.
- Free-tau per-pixel fitting honours the fit window on the GPU path as well, by restricting the residual and the degrees of freedom to the window. That path runs `least_squares` per pixel across a thread pool rather than on the GPU proper, so it was a slice rather than a kernel change.
- The GPU per-pixel path honours a fit window. Fixed-tau and the one-exponential grid scan now take the window and exclusion bands, so dropping a reflection peak out of the fit no longer forces the CPU path, which is the case where the GPU was wanted most. `intensity` and the `min_photons` mask are still computed over the whole decay, matching the CPU, and only the projection and chi-squared see the window. CPU/GPU parity is tested with a window active on both paths. Free-tau, one-exponential with a time-varying background, and tail fits still fall back and say which one applies.
- In-app explanations of the fit settings. An information icon on the Fitting Parameters, IRF and Masking section headers, and next to the optimizer choice in Expert Fit Settings, opens a single window covering six topics: fit model, component count, fitting mode, optimizer, IRF source and masking. Every option in those sections gets a paragraph on what it does and when to pick it, along with the caveats that are easy to miss: that a lower chi-squared alone does not justify an extra component, that a tau near the IRF width is unresolved rather than measured, and that the Coates correction leaves the decay non-Poisson while the default cost function still assumes it is. The text lives in `flimkit/UI/fit_help.py` and the icons sit inside label rows that already existed, so no panel grew.

### Fixed
- GeoJSON ROI round trips now preserve rectangle, ellipse, polygon and freehand geometry, names, fractional coordinates, colours and supported statistics. Ellipses export as polygon approximations with exact bounds, plain external polygons import as polygon ROIs, and invalid replacement payloads no longer clear existing regions.
- One-component free-tau per-pixel fitting gave different answers depending on whether a GPU backend was selected: the CPU path has always used the 200-point lifetime grid scan for a single exponential, while the backend path used the SciPy solver, so the two were running different algorithms on the same data. Both now use the grid scan and agree exactly. Found and fixed by Zhen Yuan (#43, #45).
- Per-pixel Gaussian and Lorentzian distribution fits ignored the fit window and exclusion bands. The summed distribution fit honoured them, so an excluded reflection peak was dropped from the global fit and left in every per-pixel map. The window now reaches the per-pixel path on CPU, Torch and MLX; background estimation, `intensity` and the `min_photons` mask still use the whole decay. Found and fixed by Zhen Yuan (#44, #46).
- `fit_per_pixel_dist` accepted `use_gpu` and never read it, so `use_gpu=False` was ignored and a backend was used anyway. Fixed alongside the distribution window work.

## [0.10.0] - 2026-08-11

### Added
- Add-on system (`flimkit/plugins/`). Analysis tools, file formats, format sniffers and phasor filters register themselves through a registry instead of being hard-coded, and FLIMKit's own tools go through the same registry a third party would use: the five Tools menu entries are now registrations in `flimkit/plugins/builtin/core_tools.py`, and the menu builds itself from what is registered. A plugin is a Python file with a decorated function (`@tool`, `@file_format`, `@format_sniffer`, `@phasor_filter`), and `examples/plugins/hello_tool.py` is a working one.
- Plugins load from four places, in order: the built-ins, installed packages declaring a `flimkit.plugins` entry point, `~/.flimkit/plugins`, then folders named in `plugins.paths` or `FLIMKIT_PLUGIN_PATH`. The home folder is never created by FLIMKit and nothing in it loads until `plugins.allow_user_plugins` is set, in `File > Preferences > Plugins` or the config file. `FLIMKIT_NO_PLUGINS=1` and `python main.py --no-plugins` skip everything, built-ins included, which gives a reproducible baseline for a published analysis.
- Loading is isolated per plugin: one that raises on import has its registrations rolled back, the traceback kept, and the rest still load. A plugin calling `sys.exit()` cannot take the app down. `Help > Plugins...` reports what loaded, what failed and why, and has a checkbox per plugin written to `plugins.disabled`.
- Built-in formats and phasor filters cannot be displaced. Registering `.ptu` does not take `.ptu` off the PicoQuant reader, and the `gaussian`, `median` and `wavelet` filters stay as they are. A plugin gets its own `plugin:<name>` config section and cannot reach the `expert` or `preferences` settings through it.
- The v1 hook signatures are frozen. `flimkit_tests/tests/fixtures/plugin_api_v1/` holds a plugin written against them that the suite loads on every run, so a change that would break an installed plugin fails the build. New hooks get added; the existing ones keep their arguments and their meaning.
- `pyproject.toml`, so `importlib.metadata` has something to read and an installed plugin can announce itself. Dependencies still come from `requirements.txt` and the version from `flimkit/_version.py`, so `install.py`, the Dockerfiles and CI are unchanged.

- Calibrated goodness of fit. `calibrated_chi2_pearson`, `calibrated_chi2_tail_pearson` and a per-pixel `calibrated_chi2` map divide the residual sum by its expected contribution under a fixed Poisson model, so the expectation is one rather than the one-count floor that keeps the existing `reduced_chi2_pearson` below it on sparse decays. The old fields stay for comparison with historical Leica LAS X numbers. Contributed by Zhen Yuan.

### Fixed
- Torch matrix products in the time-varying-background path were losing precision on CUDA, where TF32 is the default for `float32` matmul. They now run at full precision under a lock that restores the previous setting, so the CUDA result matches CPU and MLX. Contributed by Zhen Yuan.
- The GPU backend cache is reset between TVB parity tests, which were leaking a backend from one test into the next.

## [0.9.19] - 2026-08-07

### Added
- Multidimensional series stitching: a fourth Stitch pipeline, "Multidimensional series", for tiled acquisitions with a z and/or time axis. It walks every (timepoint, z) plane, stitches the overlapping tiles for that plane into one canvas and fits it, rather than treating overlapping positions as independent fields of view (issue #21). One decay is pooled across the whole series and the lifetimes are held fixed for every plane, so amplitudes stay comparable between timepoints; `pool_stride` subsamples that pooling since it only needs photon statistics. Output is one directory per (t, z) plus a `*_series_index.json` manifest, and the FOV preview gains a plane slider that loads each from disk. Filenames follow the same `region_tX[_sY][_zZ].ptu` convention as the timelapse and z-stack batch fits, sharing `parse_timelapse_filename` with them. Verified on a 231 timepoint, 2 tile, 3 z-plane set (1386 files).
- Tile positions from an XLIF or LIF are refined against the tile overlap before stitching. On the test set the nominal stage coordinates put both tiles at the same y when the images show a 23 px offset, which drops the overlap correlation from 0.77 to 0.04, so refinement is not optional. With no metadata the positions are recovered from the overlap alone, which needs structure in the overlap and is unreliable on sparse samples.

### Fixed
- The multistart optimiser was searching unscaled parameters, so lifetimes in seconds and amplitudes near one were treated as comparable step sizes. Contributed by Zhen Yuan.

## [0.9.18] - 2026-07-22

### Added
- Tail fit: bare exponentials fitted past the decay peak with no IRF and no reconvolution, `y(t) = sum A[i] exp(-(t-t0)/tau[i]) + Bkgr`. Reports the Leica quantities (per-component intensities `I[k] = A[k]tau[k]`, `I_sum`, `A_sum`, `t0`) alongside the usual amplitude- and intensity-weighted mean lifetimes. `t0` is pinned to the decay peak by default because it is strongly correlated with the amplitudes; free it from expert settings or `--fit-t0`. Available in FOV, batch and stitch modes, and as `--fit-model tail` on the CLI.
- Measured-IRF alignment. A scatter PTU or `.pck` taken in a separate acquisition carries a different sync delay, so its peak can sit hundreds of bins from the decay rising edge, which the fit could not close with its two-bin shift. The offset is now measured and applied, so the fit no longer comes back quietly wrong.
- Tile positions can come from a `.lif` as well as an `.xlif`, proven bit-identical on a 90 tile mosaic.
- LAS X CSV and tab-delimited IRF exports are accepted, including files with a ragged preamble. Contributed by Zhen Yuan.
- `SECURITY.md`, a pull request template, and contributor credits in the acknowledgements.

### Changed
- tkinter is decoupled from the core modules, so the fitting, format and phasor code imports on a headless machine.

## [0.9.17] - 2026-07-17

### Added
- User-settable fit window and exclusion bands (`--fit-start-ns`, `--fit-end-ns`, `--exclude-ns`), so a reflection peak mid-decay can be dropped from the fit. The per-pixel path now honours the window at all: it previously projected over every bin, IRF rise and artefacts included.
- Pile-up can go in the forward model (`n_sync=`) instead of correcting the data, which keeps the fit Poisson.
- Z-stack analysis mode: fit an axial stack of `region_zX.ptu` slices (one PTU per z-slice, as exported in Leica `.sptw` workspaces) as a single field of view. All slices are pooled to fit one shared reference lifetime, then each slice gets per-pixel amplitude/intensity maps with τ locked, so lifetime is held constant through the stack while composition can vary with depth. Writes per-slice maps and lifetime images, `(Z, H, W)` stacks, and a z-series CSV/JSON/plot. In the GUI it is a toggle next to the input file in the Single FOV tab, with a z-slider in the FOV preview; also in the terminal UI and via `zstack_flim_fit` on the CLI. Mirrors the timelapse pipeline with z as the stack axis instead of time.
- ISS `.ifli` files route straight to phasor analysis with fitting disabled, since frequency-domain data has no decay to fit.
- `ptufile`, `sdtfile` and `lfdfiles` dependencies (all ship wheels; `sdtfile` is pure-Python), also added to the PyInstaller hidden imports and `validate_installation.py`.
- A test workflow in CI, and Docker images built and published from CI.

### Changed
- PicoQuant `.ptu` and Becker & Hickl `.sdt` reading now delegate to Christoph Gohlke's maintained, cited `ptufile` and `sdtfile` libraries. Before switching, both were validated against FLIMKit's own decoders on real data: `.ptu` matched `ptufile` across 32 files (Leica, PicoQuant, Chroma, Zeiss; image and point-mode) and `.sdt` cubes were bit-identical to `sdtfile`. This puts format correctness on established libraries and, for `.ptu`, is faster and handles large multi-frame files that were slow or memory-heavy before (a Zeiss 1442-frame file that previously took ~18 min / ~5 GB now decodes in ~3 s). Same `(Y, X, H)` cube and metadata, so the fitter, phasor, stitching and GUI are unchanged.
- FLIMKit's original hand-rolled `.ptu` and `.sdt` decoders are preserved as an independent reference and cross-check in the separate `flim-native-decoders` repository, with the comparison scripts that reproduce the match.
- `.pck` Check / IRF files are still read by FLIMKit's own `read_pck` (`ptufile` exposes only their tags). ISS keeps its own reader, since no published library covers it.
- Photonscore `.photons` reading moved to the `photonsfile` package, spun out of FLIMKit and published to PyPI.
- Format detection and the supported-format table moved into `flimkit/formats/flim_file.py`; documentation moved into `Docs/`; Docker files moved into `docker/`.

### Fixed
- Drag and drop, and the name auto-population when loading a single FOV file outside a project.

## [0.9.16] - 2026-07-14

### Fixed
- Pile-up correction was being fed the photon count instead of the excitation-pulse count. Coates needs `N_sync`, the number of pulses the histogram accumulated over, and every call site was passing the TTTR record count; in the B&H and Photonscore readers that value was literally the total photon count. On a real PTU the true rate is 0.00069 photons per pulse and FLIMKit reported 97.4% pile-up and advised correcting it. In the per-pixel path the per-pixel figure collapsed to one pulse, which zeroed the decay outright. `N_sync` now comes from the real pulse count per format, and Coates refuses any count that cannot be one.

## [0.9.15] - 2026-07-03

### Added
- ISS file format support (branch `feature/iss-format-support`, version `0.9.15.dev0+iss`): new `flimkit/ISS/` package mirroring `flimkit/PTU/` to read ISS lifetime data. Primary target is the time-domain triplet (`.TAGTIME`/`.TAGCHANNEL`/`.TAGDECAY`) returning the same `(Y, X, H)` decay cube + metadata as the PTU reader; secondary is the frequency-domain phasor `.ifli`. Planning stage, blocked on real ISS sample files. Tracked in issue #19. Specs provided by Jeff Liao (ISS).
- Becker & Hickl `.sdt` format support (branch `feature/bh-format-support`, version `0.9.15.dev0+bh`): new `flimkit/formats/BH/` package reading B&H SPC TCSPC FLIM histograms. The decoder (`decode.py`) is original FLIMKit code written from B&H's official SPCM file-structure documentation; `reader.py` returns the same `(Y, X, H)` decay cube + metadata as the PTU/ISS readers and is wired through `FLIMFile`, so the fitter, intensity images and FLIM images work unchanged. Validated against real B&H samples (SPC-150NX / SPC-150N / SPC-180NX FIFO-image files); summed and per-pixel fits run end to end. Adds `lz4` for LZ4-compressed blocks. Thank you to Becker & Hickl (Dr. Jens Balke and Enzo Marscheck) for the format documentation and sample data.
- Photonscore `.photons` format support (`flimkit/formats/PS/`, branch `feature/new-file-formats`): pure-Python reader for Photonscore LINCam files (the D7 container), decoded with no native dependency and validated bit-exact against the Photonscore SDK on a 284-million-photon sample. Position-sensitive detector, so the image is formed by binning each photon's (x, y) position and the decay by histogramming the TCSPC micro-time; `dt` to time from the file's `TacChannel` attribute. Optional numba acceleration for the varint decode with a numpy fallback. Backed by the now-public D7 specification (github.com/photonscore/d7, Apache-2.0). Wired through `FLIMFile` and the GUI file pickers / folder scans, so the fitter, intensity images and FLIM images work unchanged. Thank you to Photonscore for the SDK, a sample file, and for open-sourcing the format. Tracked in issue #20.
- Time-varying background correction (FLIMfit-style `B = V·b(t) + Z`): supply a measured fluorophore-free reference PTU and the fit removes a scaled, time-varying background instead of only a flat offset
- Available across summed and per-pixel fits (discrete fixed-τ / free-τ / 1-exp grid scan, and unimodal distribution), on CPU, PyTorch and MLX, with a non-negative per-pixel `tvb_scale` map
- Exposed via CLI (`--tvb-ptu` / `--tvb-channel`), all GUI fit tabs (Single-FOV, Batch-FOV, Tile-Stitch, Batch-ROI; the tile pipeline aligns the background per tile), and the Python API (`tvb_profile=` / `fit_tvb=`)
- Per-pixel scale exported as `*_tvb_scale.tif`; summed-fit summary gains a TVB-scale line
- 28 regression tests (`test_tvb.py`) covering loader, model, bounds, cost classes, summed/per-pixel recovery, CPU/GPU parity, and exports

### Notes
- Anthropic's Claude AI assisted with parts of the implementation. All scientific design and method selection are the author's own work.

---

## [0.9.13] - 2026-06-09

### Added
- Gaussian and Lorentzian lifetime distribution fitting (Lakowicz §4.11.2): continuous α(τ) distributions as an alternative to the discrete multi-exponential model
- Per-ROI distribution fitting via Differential Evolution + Levenberg-Marquardt with full IRF reconvolution
- Per-pixel distribution maps: 2D GPU grid scan for unimodal fits (MLX/Torch); scipy parallel LM fallback for bimodal
- Expert settings toggle: Discrete / Gaussian distribution / Lorentzian distribution, with 1 or 2 components
- Distribution-specific results display: τ̄_amp, τ̄_int, σ/Γ, FWHM, amplitude fractions per component
- 11 new tests covering kernel properties, basis grid construction, τ̄ recovery, and per-pixel map shape

### Notes
- Anthropic's Claude AI assisted with parts of the implementation. All scientific design and method selection are the author's own work.

---

## [0.9.12] - 2026-05-20

### Changed
- Switched cell segmentation masking from Cellpose to Cellpose-SAM

---

## [0.9.11] - 2026-05-10

### Changed
- Updated PhasorPy calls to match API changes in v0.11
- Added phasor spatial filtering options (Gaussian, median, wavelet) to GUI and API

---

## [0.9.10] - 2026-05-05

### Fixed
- GPU fitter tests and CI pipeline

---

## [0.9.9] - 2026-05-01

### Fixed
- Fixed bugs in image tools, interactive module, and test suite introduced in 0.8.9
- Improved test coverage and mock data for decode, ground truth, and integration test cases

---

## [0.9.x] - 2026-04-07 to present

### Added
- Phasor panel embedded in the GUI: live phasor histogram and intensity image update as cursors are placed, and FRET
- ROI analysis panel for placing and measuring regions directly on fitted FLIM images
- Session restoration for stitched ROIs (FOV preview and summed fit now restore correctly)
- Undo/redo system with menu and button states (Ctrl+Z / Ctrl+Shift+Z)
- Project tree view in left sidebar browser for multi-PTU scans
- Four ROI drawing tools: rectangle, ellipse, polygon, freehand
- QuPath GeoJSON export and import for ROI round-tripping
- Per-region lifetime and photon count statistics with CSV export
- Progress bars throughout fitting and stitching pipelines
- Auto-save to NPZ for all session types
- Keyboard shortcuts: undo/redo, zoom, menu accelerators
- Better error messages across the codebase

### Changed
- Refactored `gui.py` with improved layout, tab structure, and controls
- PTU reader updated and optimised
- `lifetime_image.py` updated with improved per-pixel lifetime image generation
- `assemble.py` streamlined for efficiency
- Stitched FLIM image export pixel size bug fixed (was saving larger than actual pixel size)

### Notes
- Anthropic's Claude AI assisted with parts of the GUI implementation. All scientific design, fitting/phasor methods, validation, and overall architecture are the author's own work.

---

## [0.8.8] - 2026-04-06

### Added
- CI/CD build workflow for macOS, Linux, and Windows via GitHub Actions
- Machine IRF creation from existing fitted data (`irf_tools.py`)
- Chunking support for memory-limited machines during per-pixel fitting
- Batch ROI processing pipeline

### Fixed
- Ubuntu build: added tkinter and libGL dependencies, hidden-import fix
- GUI windowing issues on multi-monitor setups
- ROI fitting algorithm accuracy

### Changed
- Switched to `--onedir` PyInstaller builds for a proper `.app` bundle (fixes the two-dock-icon issue)
- Standardised on Python 3.12 (attempts at 3.13 and 3.14 dropped)
- Tile stitching algorithm overhauled. Removed stitch line artefacts, added three-pass phase-correlation registration
- Removed deprecated `stitch.py` and `fix_missing_tiles.py`, replaced with integrated modules
- Machine IRF now supported as input to phasor analysis

---

## [0.6.x] - 2026-03-13

### Added
- Phasor analysis: interactive cursor tool, automatic peak detection, two-component decomposition, batch processing, session save/load
- `phasor_launcher.py` and `phasor_cli.py`
- `phasor/signal.py` for phasor computation helpers
- Intensity thresholding for fitting and image export

### Fixed
- Corrected phasor image region visualisation
- Various fitter and test fixes

### Changed
- Poisson cost function now default (better statistics for low-count bins)
- `configs.py` extended for machine IRF configuration
- Requirements updated with phasor dependencies

---

## [0.3.x] - 2026-03-03 to 2026-03-12

### Added
- Versioning system (`_version.py`)
- Test suite infrastructure
- Raw photon reader for image stitching
- IRF reconstruction workflow (`irf_reconstruction_validation.ipynb`)

### Fixed
- Missing source lines, CLI call issues, shebang paths

### Changed
- Renamed package from `pyflim` to `flimkit`
- Re-added stitching with optimisations

---

## [Initial Commit] - 2026-02-27

First commit - basic FLIM fitting, CLI, IRF estimation from XLSX, user prompts and defaults.
