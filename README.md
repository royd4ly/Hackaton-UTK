# Project 1.28 · FluCam on-axis image recognition

Rank distinct FluCam TIFFs by their image evidence for an on-axis view. The offline review includes band overlays and a reason for every abstention. The [on-axis recognition notebook](on_axis_alignment.ipynb) walks through the acquisition procedure, frame ranking, and mask sensitivity.

## Included data

Keep both archives in the project root. The review reads ZIP files directly.

| Archive | Contents |
| --- | --- |
| [TIF Files Known.zip](TIF%20Files%20Known.zip) | 18 FluCam TIFFs at 14 recorded settings, plus three HAADF TIFFs and a JPEG. The inventory command selects the FluCam TIFFs for ranking. |
| [TIF Files Unknown.zip](TIF%20Files%20Unknown.zip) | Two FluCam TIFFs for review without recorded settings. |

## Run the review

From the project directory, use Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
python -m kikuchi prepare --input "TIF Files Known.zip" --reference config/on_axis_reference.json --out runs/inventory
python -m kikuchi review --input "TIF Files Known.zip" --manifest runs/inventory/manifest.csv --reference config/on_axis_reference.json --out runs/on_axis_known
python -m kikuchi review --input "TIF Files Unknown.zip" --out runs/on_axis_unknown
python -m unittest discover -s tests -v
```

Use an extracted directory or ZIP for a sweep. For mixed archives, use `prepare` and pass its manifest to select FluCam TIFFs. For a folder of FluCam TIFFs or a single TIFF, run `review` directly. Each review writes `review.html`, `ranked_frames.csv`, `review.json`, and a PNG overlay for each distinct frame. The CSV retains each original filename.

After running the commands, open `runs/on_axis_known/review.html` or `runs/on_axis_unknown/review.html` in a browser to inspect the full local reviews.

Use `detect` for standalone band overlays and comparisons with the [provisional manual traces](annotations/band_traces.json).

```powershell
python -m kikuchi detect --input "TIF Files Known.zip" --manifest runs/inventory/manifest.csv --annotations annotations/band_traces.json --out runs/band_proposals
```

## Read the result

The selector finds the bright disk, masks the core and circular cutoff, then looks for three separated band proposals crossing near the center. Eligible images are ranked by fine angular contrast. The recorded settings and any acquisition reference are added after scoring. Acquisition filenames store signed hundredths of a degree, in α then β order. For example, `+304` displays as `+3.04°`.

The wider acquisition-confirmed [110] view at **(−3.08°, +2.88°)** ranked first in the known sweep. Two of 18 frames met the review criteria, and both crossings rely on extending visible segments. The cutoff view at the confirmed setting and both frames in the unlabeled archive abstained. The shortlist needs verification on a fresh sweep with an independently confirmed on-axis frame.

The [mask audit CSV](docs/flucam-mask-audit.csv) preserves the archived comparison across all 18 known frames. The contact sheet shows the frames in review order, with recorded settings in degrees and both [110] reference views marked. [Open the full-size contact sheet](docs/known-sweep-summary.png).

![Contact sheet of all 18 known FluCam overlays in review order](docs/known-sweep-summary.png)

The top-ranked overlay below shows the proposed intersection as an amber cross.

![Top-ranked FluCam view with proposed bands and an extrapolated crossing](docs/confirmed-110-overlay.png)
