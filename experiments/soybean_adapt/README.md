# Synthetic soybean adaptation pilot

Use the same Trinity environment as job 26131. Upload soybean_adapt.zip directly without extracting it.

    cd ~
    source ~/venvs/nerfstudio_new/bin/activate
    python3 soybean_adapt.zip check && python3 soybean_adapt.zip pilot

One Slurm job (compute-group, 1 GPU, 4 CPUs, 48 GB host RAM, 6 h limit). Save the printed directory. No original files are changed. Needs NumPy, SciPy, Pillow, cc, CUDA PyTorch and compatible torchvision. Use --source and --weights for relocated copies. The checkpoint must have the SHA-256 recorded in the prior diagnostic. Optional selftest checks CPU geometry, synthetic association, labels and the split without accessing Trinity data. Read the code using unzip -p soybean_adapt.zip __main__.py.

    run=$(ls -dt "$HOME"/soy_adapt_*/ | head -1)
    tail -n 25 "$run"/logs/*.log
    python3 "$run/adapt.zip" summary --run "$run"

Prefer the exact run directory if multiple jobs exist. Check Incomplete. The output adapt_review.zip contains logs, tables and previews only. The weights and patches stay under the run directory. If a job timed out, wait for it to stop, then run python3 "$run/adapt.zip" resume --run "$run". This reuses the completed two-epoch model and completed target tables. Partial training restarts from the original checkpoint. Never resume an active job.

## Design
Thirteen training plants and 15 evaluation plants. No plant or numeric recording prefix appears on both sides. Names and indices are in plan.json. Each training plant serves as a center once, plus 12 neighbors using a 3 by 5 grid with two vacant corner positions. Use the same yaw and neighbors across spacings. Evaluation always uses the full 15-place grid with separate plants. It includes the three prior diagnostic targets and three additional central plants. The original detector's seven source images lack complete provenance. The split covers synthetic adaptation only. Prior experiments on these reconstructions make this an exploratory pilot.

Units follow the previous experiment. The cropped 1st to 99th percentile vertical extent of predicted pod vertices is normalized to one. D=0.31722937577. Rows are 1.5 D apart. Perspective rendering uses known RGB points and depth; it permits plant intersections. No real field density in plants per square metre is implied.

Supervision uses existing automatically predicted strict 3D IDs projected through the depth buffer, unique across plants. Missing or fragmented original labels can propagate. Every view labels all plants. Up to 208 native-scale 640-pixel crops from four orientations per treatment and four treatments (alone, 1.5D, 1D, 0.5D). Omit masks smaller than 20 pixels and empty crops. Two epochs with flips and brightness changes, batch one, AdamW at 0.00005, fixed backbone and BN statistics. No training or checkpoint selection on reviewed counts. The adapted checkpoint is separate from the original. The saved model is experimental.

## Readout
Evaluate original and adapted detectors at matched poses, with original thresholds, for isolated, 1D and 0.5D plots. Run each fusion schedule on the same 14 level views or its seven-view subsets. Three supporting views are required for tracks. Masks are associated using common 3D voxels under known geometry. nearest uses closest planted center in the horizontal plane. path uses shortest paths on an unlabeled voxel grid (step 0.014 normalized units), anchored at estimated bases. Weak graph votes revert to nearest. Base estimates are synthetic and may be wrong. Both methods are scored on the same tracks.

Primary comparison is paired absolute count error, adapted vs original under nearest, both14. Evaluate path vs nearest separately on each detector. Compare each spacing to its own isolated control. Review from_neighbors, assigned_away, distinct_supported and duplicate_supported to flag improvements driven by compensating errors. Track origin is a majority vote over source point owners. Mixed tracks with no target majority are treated as non-target. Distinct supported IDs require a majority pod label on a target-origin track. matched3 is the number of projected target IDs matched in three or more views at IoU >=0.25, with at least 20 visible pixels per view. Review views.csv for saturation at 200 detections and overlays for missed pods. These are diagnostic proxy measures. Reviewed counts from Table S1 are read at summary only. The experiment does not validate harvested counts, natural canopy growth or independent video reconstruction.
