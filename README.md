# Soybean virtual canopy

How much does a camera need to see to distinguish plots with different pod loads? This repository accompanies the virtual soybean canopy study by Jiangsan Zhao and Xuean Cui. It contains simulation code, exported measurements and analyses for two experiments with the same 28 reconstructed soybean plants.

## Reproduce the analyses

Use Python 3.11 or 3.12 in a fresh environment on Linux. From the repository root run

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The program writes derived tables and figures to `results/` and rebuilds three Python ZIP applications in `build/`. It uses the supplied measurements. No GPU, video, model download or job submission is involved. Repeating the command replaces generated outputs. Run Python with assertions enabled.

To reproduce only the screening analysis from S1, run the following from the root.

```bash
mkdir -p screening_run
cp Supplementary_Data_S1.csv screening_run/
(cd screening_run && python ../screening/selection.py)
```

## What the results mean

The reference is a manual count of visible pods on each isolated reconstruction, checked against video. Proxy IDs are automatically derived labels used to track individual pods. The two denominators differ. The virtual scenes use supplied geometry and camera poses. These comparisons do not establish harvested yield, time savings or accuracy in naturally grown canopies.

- **Focal plants.** Fifteen plants were assessed alone and with neighbours. The other 13 were used for the separate detector adaptation comparison. Both groups contributed plants to the whole-plot experiment. The main detector was trained on seven real frames of uncertain plant origin.
- **Plot screening.** Four blocks × five load levels × two layouts × two densities give 80 plots, each evaluated at 14 and 28 views. These reuse the same plants and 20 mixtures. At 28 views the system ordered 432/480 cross-block pairs at different levels and 58/120 within levels correctly. These are repeated comparisons.
- **Selection.** At both densities the shortest observed lists retaining the four highest references among 20 plots included six plots in triangular rows and eight in regular rows at 28 views. These are retrospective cut-offs. Layout changes also alter row spacing.

## Files and experiment map

| Source | Purpose |
|---|---|
| Supplementary_Data_S1.csv | Paired plot totals, track categories, precision and recall for 160 observations |
| Analysis/plants.csv, plant_roles.csv, original_mixtures.csv | Slot assignments, reviewed counts, detector groups and neighbour pool |
| data/all_results.csv | Native images, isolated virtual controls and crowded scenes, per focal plant |
| data/plot_results.csv, data/plant_results.csv | Separate walking-camera experiment with the first 15 mixtures |
| experiments/geometry.py, Analysis/layout.py | Export plant positions, yaw and camera centres. Check all 3,000 assignments and draw the Figure 1 layout |
| Analysis/phenotyping.py | Redraw Figures 2–6 from archived measurements and calculate paired bootstrap intervals, missed-ID shares and whole-plot errors |
| Analysis/fig7.py, Analysis/analyse.py | Figures 7–8, slope, track changes, cancellation, ranking model and block sensitivity |
| screening/selection.py | Figure 9, shortlist curves, direct selection, shortfalls, quota and block analyses |
| Analysis/README.txt | Detailed variable definitions and model assumptions |

In the focal and walking-camera files, scene suffix 1.0 means standard density and 0.5 means double density. In S1 these are coded 1 and 2. For crowded scenes, composite means tiled detection and composite@full means full-image detection. Isolated controls are repeated across layouts. The analysis takes one copy per plant and camera setting. Figure 1 is a plan-view schematic only. The photographic panels require source imagery. Figures 2–6 are new plotting implementations using a fixed bootstrap seed and 20,000 plant resamples. Styling and interval rounding can differ from the manuscript. The loss table includes the rare low-visibility category.

## Rendering and detection

The worker source is provided for inspection and reuse. The following optional local tests require a C compiler on Linux. They do not submit jobs.

```bash
python experiments/build.py --test
python build/soy_c15.zip --help
python build/soy_podload.zip --help
python build/soybean_adapt.zip --help
```

The modules read resources from the ZIP at runtime. Use the build command before running them. The soy_c15 worker handles native poses and focal scenes. The soy_podload worker builds 16 blocks of jobs with five mixtures each. The soybean_adapt worker covers the comparison detector. See the respective __main__.py files for dataset paths, options and scheduler settings.

Full regeneration needs private recordings and trained checkpoints, the original per-plant camera manifests, labelled surface arrays and point clouds, SVRaster, PyTorch, torchvision, CUDA and a compatible Slurm environment. Configure the paths and partitions for your installation before use. The scripts retain study-specific directory conventions. The original walking-camera worker for the first 15 plots is unavailable here. Its exported per-plant and plot results are included for reanalysis. Raw recordings, trained models and annotated clouds are excluded. Contact the corresponding authors about access to those materials.
