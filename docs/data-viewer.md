# Data Viewer

The Data Viewer is an interactive window over a project's results tables. It joins the
features, the tracking results and the classifier predictions into one table with one row
per object, then lets you plot any feature, filter on any column, fit curves, map a plate,
embed the objects in two dimensions and open the objects you pick in napari. It can also
compare several projects and grade the batch effects between them.

It is a Plotly Dash app in its own window (pywebview). If no window can be opened, the
viewer is still served at `http://127.0.0.1:<port>` and works in a browser.

---

## Requirements

The viewer is part of the `analytics` extra. The Windows installer and the `headless`
extra include it. For a source checkout:

```bash
uv pip install --system -e ".[analytics]"
```

| Package | Used for |
|---|---|
| DuckDB, PyArrow | Reading and joining the tables |
| Dash, Plotly, Dash Mantine Components, dash-ag-grid, dash-dynamic-grid-layout, dash-iconify | The window, charts, tables and panel grid |
| pywebview | The native window: WebView2 on Windows, GTK or Qt WebEngine on Linux |
| kaleido | PNG and SVG export. kaleido 1.x also needs Google Chrome. Without them, HTML export still works and PNG/SVG say what is missing |
| umap-learn | UMAP in the embedding panel. PCA and t-SNE come from scikit-learn |
| pacmap (opt-in, `pip install bfs2[pacmap]`) | PaCMAP in the embedding panel |

The per-track MP4 export uses `imageio-ffmpeg` and `matplotlib`, which BFS2 already installs.

---

## Opening the viewer

The viewer needs a features table under the project's `features/` folder. Tracking results
(`tracked/`) and classifier predictions (`classification/`) are joined in when they exist.
When a scene has several tracking runs, the newest one is used; the classifier run is picked
in the rail.

### From the BFS2 app

1. Open **Visualize → Napari Viewer**.
2. Pick the **image** and **mask** sources (TIF folders or OME-Zarr). The viewer itself only
   needs the features table; the sources are what napari opens when you send objects to it.
3. Tick **Data Viewer (interactive analysis window)** and press **Open Data Viewer**.
4. After changing the sources, **Update Data Viewer** sends them to the open window. **Stop**
   closes it.

If **Enable Annotation Mode** is on, the napari window the viewer opens starts with the
annotation interface, so misclassified cells can be corrected from the viewer.

The Claude assistant presses **Open Data Viewer** only when your message asks for it (see
[Asking Claude about a view](#asking-claude-about-a-view)).

### From the command line

```bash
bfs data_viewer "D:\plates\P1"                     # one project
bfs data_viewer "D:\plates\P1" --mode plate        # force a view mode
bfs data_viewer --project_roots "D:\plates\L3;D:\plates\L6" --chain BROffsetCorrected_Crop
bfs data_viewer --workspace laser-series           # a saved comparison
```

| Option | Meaning |
|---|---|
| `project` | The project folder to open |
| `--project_roots "A;B;..."` | Several projects to compare instead (see [Comparing projects](#comparing-projects)) |
| `--workspace NAME` | A saved comparison: its name, or the path of its `workspace.json` |
| `--chain NAME` | The preprocessing chain the compared projects' feature tables are read on. Default: one every project has, non-denoised first |
| `--mode` | `auto` (default), `tracking`, `timelapse`, `plate` or `single` |
| `--port`, `--debug` | Serve on a fixed port; Dash dev tools and verbose logging (also `BFS_DV_DEBUG=1`) |

`bfs data_viewer` passes no image or mask folders, so napari has no images to open from that
window. Open the viewer from the Visualize page when you want the napari link, or start the
launcher module directly with the folders:

```bash
python -m bfs2.ui.dashboard.launch --project-root /path/to/project \
    --image-dirs /path/to/images --mask-dirs /path/to/masks \
    --source-type tif --session-id dev
```

### Comparing projects

Several projects, for example one plate imaged at four laser powers, open in one window as
one table with a `dataset_id` column.

- **From the app:** under the launcher, turn on **Compare projects**, set the **Folder holding
  the projects**, pick two or more **Projects** and a **Features chain** they all have, then
  press **Open comparison**. **Update comparison** sends another set to the open window
  without restarting it.
- **From the command line:** `bfs data_viewer --project_roots "A;B;C"`, or
  `--workspace <name>` for a set saved from the Batch QC drawer.

In a comparison:

- The rail gains a **Projects** section. Untick a project to leave it out of every view; an
  empty selection means every project.
- Scenes are listed as `<project> :: S0`, and the charts open coloured by **Dataset**.
- A napari push opens the scene's own project, in a napari session per project. A double-click
  or **Show in napari** under All scenes opens the project and scene of the point clicked.
- The **Batch QC** drawer opens on the compared projects.
- The plate-map editor is hidden.

The window keeps its presets, logs and exports in its own folder:
`~/.bfs2/data_viewer/workspaces/compare-<id>/`, or `~/.bfs2/data_viewer/workspaces/<name>/` for
a saved workspace. CSV feature tables are read through parquet copies under
`~/.bfs2/cache/data_viewer/batch_qc`. Nothing else is written into a compared project, except
that opening napari on one of its scenes writes the napari link folder (`.napari_ipc/`) there,
as a single-project viewer does.

---

## The window

| Area | What it holds |
|---|---|
| Header | The view-mode select, **Views & export**, **Batch QC**, **Ask Claude**, a live badge and the light/dark switch. The subtitle names the mode and the data, e.g. `Plate / endpoint · 3D · 25 scenes · 9,815 objects` |
| KPI strip | The key numbers of the current mode, over the filtered objects ([KPIs](#kpis)) |
| Filter chips | `N of M objects · k hidden`, one chip per active filter, Undo, Redo and **Filter sets** ([chips](#active-filter-chips-undo-and-filter-sets)) |
| Rail (left) | Data, Filters, Quality control, Chart, Tracks, Classifier and Advanced sections. The burger icon collapses it; **Advanced → Rail width** or the drag handle on its edge resizes it |
| Panel grid | The main chart and any extra panels ([Charts and panels](#charts-and-panels)) |
| Curve fit card | Under the grid ([Curve fits](#curve-fits)) |

Every view (main chart, extra panels, tables, KPIs, chips) reads the same filter state, so a
filter change redraws each view once.

---

## Data-type modes

The viewer picks a mode from the data, looking at every scene:

| Order | Condition | Mode |
|---|---|---|
| 1 | Tracking results in any scene and more than one timepoint | **Tracking timelapse** |
| 2 | More than one timepoint | **Timelapse (untracked)** |
| 3 | More than one scene, or well metadata | **Plate / endpoint** |
| 4 | Otherwise | **Single sample** |

2D or 3D is taken from the data separately and shown beside the mode.

### What each mode shows by default

Y is the size column (volume in 3D, area in 2D) unless you pick another feature.

| Mode | Default view | Scene |
|---|---|---|
| Tracking | Line chart of Y over time, one line per track, coloured by class when a classifier ran; the lineage tree; a second line panel | One scene |
| Timelapse | Class fractions over time (stacked area), or a box of Y per timepoint without classes; a histogram of Y; a table | One scene; **All scenes** offered |
| Plate | Box of Y per well or group; the plate map; class fractions per group (a bar of mean Y without classes); a table | **All scenes** when there are several |
| Plate with doses | The dose-response chart of median Y per well beside a plate map of the same median; the fit card in Dose-response mode. Used when a `Metadata_*` column is named like a dose (`conc`, `dose`) | **All scenes** when there are several |
| Single | Scatter of another feature against Y; a histogram of Y; the 3D objects (3D only); a table | The scene picker is hidden |

### Controls per mode

The rail shows only the controls the mode and the data can use.

| Control | Shown in | Also needs |
|---|---|---|
| Scene | Tracking, Timelapse, Plate | |
| Max tracks, Tracks, Trellis columns, Min track length, MP4 export | Tracking | Tracking results |
| Timelapse interval, X units, Timepoint filter | Tracking, Timelapse | More than one timepoint |
| Nearest neighbours, 3D mode, 3D timepoint, grey context dots, zone | Tracking | 3D data |
| Class, Confidence | All modes | Predictions; confidence values |
| Size outlier rule | All modes | A size column |
| Classifier, Compare classifiers | All modes | Prediction runs on disk |
| KPI settings (positivity, controls, Z′) | Timelapse, Plate, Single | |

### Switching modes

The header select lists **Auto** first, e.g. `Auto (Plate · 3D)`, then each mode. A mode the data
cannot fill is listed disabled with the reason, e.g. `Tracking timelapse — no tracking
results`. Picking a mode applies its default view (or your saved default for that mode) and is
remembered for the project in `.data_viewer/viewer_settings.json`; **Auto** clears it. The
`--mode` launch option overrides both for that launch.

A saved view opened in another mode is adapted, and a notice says what changed, for example
`Adapted preset 'qc' (saved in Tracking timelapse mode): removed Lineage; line → scatter`.
Controls the mode hides are dropped, so a hidden filter never narrows the data.

---

## The rail

### Data

- **Scene**: one scene, or **All scenes** in the timelapse and plate modes.
- **Visualize in napari**: sends the selected tracks or object to napari. It is disabled under
  All scenes, because napari shows one scene at a time.
- **Edit plate map…**: the plate-map editor ([Dose-response](#dose-response-and-the-plate-map)),
  in the plate, single-sample and untracked timelapse modes. Tracking mode and a comparison hide it.

In a comparison, a **Projects** section comes first: the projects every view includes.

### Filters

| Filter | Behaviour |
|---|---|
| Class | Keeps the picked classes; empty keeps every class |
| Confidence | Keeps objects whose classifier confidence lies in the range |
| Timepoint | A range of whole timepoints |
| Feature filter rows | One numeric column each; see below |
| Category filter rows | A column and the values to keep, or with **Exclude these values**, to drop |

All filters combine with AND. Several category rows, and the class picker, combine with each
other the same way. **Reset filters** clears every filter, QC rule and selection.

**Feature filter rows.** **Add feature filter** opens the feature browser; the feature you
pick becomes a row with:

- **Min** and **Max** boxes. Typed values are exact; a blank box is an open bound.
- Percentile presets **All**, **1–99**, **IQR**, `>p95` and `<p5`. Percentiles are
  computed over the whole project, so a preset means the same cut whatever scene or class is
  shown.
- A 30-bin histogram of the column over the objects the other filters keep, with the whole
  project as a faint outline and the kept range shaded. Drag across it to set the range.
  **Log** switches the axis for columns with only positive values.
- **Include missing (n)**, **Invert** and a remove button.
- A footer: `Keeps 4,132 of 9,815 (42.1%)`, or `Full range · not filtering`.

| Row state | Objects missing the feature |
|---|---|
| Full range (whatever the toggles) | Kept: the row adds no filter |
| Narrowed | Hidden, unless **Include missing** is on |
| Narrowed and **Invert** | Values outside the range are kept; missing values still follow **Include missing** |

When the table has a column flagging merged objects, a row for it is open at launch. It
filters nothing until you narrow it.

**Feature browser.** The **Browse** buttons beside X axis, Y and Color by, and **Add feature
filter**, open the same browser:

- Features are grouped by compartment, channel and family, with short names. The shared
  preprocessing-chain suffix is not shown; the full column name is the tooltip.
- Search matches every word, e.g. `nuc mean C1` finds the mean intensities of the C1 nuclei.
  Arrow keys move, Enter picks, Escape closes.
- **All**, **Favourites** (starred) and **Recent**. Stars and recent picks are kept in the
  browser, per picker.
- Browse beside X and Color by sets the pick; beside Y it adds the pick.

### Quality control

The QC rules flag objects; the **QC mode** decides what happens to the flagged ones. The
section title shows a badge with the active rules.

| Rule | Flags | Default |
|---|---|---|
| Size outlier rule | Objects whose size (volume, or area in 2D) is above the outlier factor × the median (**Above**), below median ÷ factor (**Below**) or either (**Both**). The median is taken over the objects the other filters keep | **Off**; factor 2.5 (1.5–10) |
| Min track length (tracking mode) | Objects of tracks with fewer timepoints than the minimum | 1 (off) |
| Edge objects | Objects whose bounding box touches the image border. Shown only when the table has `gpu_bbox_*` columns. The border is 0 and the largest box coordinate any object reaches; an axis on which no object starts at 0 (a cropped volume) flags nothing | Off |

| QC mode | Effect |
|---|---|
| **Hide flagged** (default) | Hides every flagged object |
| **Show only flagged** | Shows only flagged objects; with several rules, the objects any rule flags |

An object a rule cannot judge (no size value, no track) is never flagged.
**Export outliers (CSV)** writes the short tracks and the flagged rows as two timestamped CSV
files.

### Active-filter chips, undo and filter sets

The row above the grid reads `N of M objects · k hidden` and shows one chip per active
filter, QC rule and selection. Each chip shows how many objects that filter alone removes
given the others (`Class: apoptotic −7,674`). The **×** on a chip removes just that filter.
The scene chip appears only where **All scenes** is offered, and its **×** selects All scenes.

- **Undo** and **Redo** walk the last 50 filter states. There is no keyboard shortcut.
- **Filter sets** saves the current filters under a name, applies a saved set or deletes one.
  Sets are stored per project in `.data_viewer/filter_sets.json`. A set restores the filters
  only, not the scene, the selected tracks or the layout. Filters on columns or classes the
  project lacks are skipped with a note.

### Chart

| Control | Notes |
|---|---|
| Type | The chart types of the current mode ([Chart types](#chart-types)) |
| X axis, Y (features), Color by | Y takes several features. Each has a **Browse** button |
| Facet by | For trellis charts, default `track_id` |
| Marker size | 2–20 |
| Trellis columns | Fixed columns; extra facets add rows |
| Timelapse interval (min/frame), X units | **Minutes** or **Hours** scale the time axis by the interval and put fit rates in those units. The interval starts at the project's recorded `frame_interval_min`, or 1 when none is recorded |
| Export chart | **HTML**, **PNG**, **SVG** of the main chart |

### Tracks (tracking mode)

- **Max tracks to plot** (default 50) caps the line traces and trellis facets.
- **Tracks** isolates one or more tracks by id.
- **± N nearest neighbours → Add** adds the tracks spatially nearest to the selection.
- **3D mode**: **Trajectory** (a path per track), **Mean** (one point per track) or **Time**
  (objects at the **3D timepoint**, with a play switch).
- **Unselected centroids (3D)**: grey context dots behind the selection.
- **Zone X/Y/Z → Select zone**: selects the tracks inside a 3D box. 3D charts have no box or
  lasso selection.
- **Export MP4 (selected track)**: a cropped xy/xz/yz projection movie that follows one track,
  beside its feature plot with a moving playhead. **FPS** 1–60, default 7; at most 600 frames.

### Classifier

**Classifier** picks the prediction run behind `predicted_class` and `confidence` (newest
first; the tooltip shows its folder). **Compare classifiers** joins other runs as extra class
columns, so panels can be coloured by each.

---

## Charts and panels

### Chart types

| Type | Shows | Modes |
|---|---|---|
| scatter | Any feature against another; a point per object | All |
| line, line+markers | Y over time, a line per track | Tracking |
| trellis | One small chart per track (or per facet value) | Tracking |
| scatter3d | Object centroids or track paths in 3D | All, on 3D data |
| histogram | Distribution of Y | All |
| box, violin | Y per group (class, well, timepoint) | All |
| bar | Mean Y per group | All |
| stacked_area | Class fractions per timepoint or group | Tracking, Timelapse, Plate; needs a classifier run or a category column |
| population | Untracked dynamics: per frame, the median Y with its interquartile band and the objects per frame on a right-hand axis; without a Y, objects per frame. Up to 12 coloured groups | Tracking, Timelapse (main chart only) |
| dose_response | Per-well median Y against a log dose axis ([Dose-response](#dose-response-and-the-plate-map)) | Plate (main chart only); needs a dose column |

A type the data cannot feed is listed disabled with the reason, e.g. `stacked_area (needs a
classifier run or a category column)`. Changing the type keeps valid axes and adjusts the
others: line charts force X to `timepoint`, box and bar charts take a grouping X.

Untracked scatters plot at most 20,000 objects; the badge says when the cap applies. The KPIs,
filters and exports always count every object. Histograms, box plots and violins are computed
in the data store and sent as summaries, so large tables draw quickly; a violin of a large
group is drawn from a sample whose quartiles equal the full group's, and its hover says so.

### Panel types

**Add panel** adds any chart type of the mode, plus:

| Panel | Shows |
|---|---|
| lineage | The lineage tree of the scene: **Parent → daughters** or **Full tree**, **Reset zoom**, **Clear lineage**, and **Export QC** (a lineage QC report in `lineage_qc/`, JSON, Markdown, CSV and SVG; **True IoU** reads the masks). Tracking only |
| table | The filtered objects: `first 500 of 80,023 objects`, rows per page, **Loaded rows** (CSV of the loaded rows, in the browser) and **All rows** (every filtered row with the table's columns, written server-side) |
| plate_map | One tile per well ([Plate map panel](#plate-map-panel)). Timelapse and Plate |
| embedding | A 2D map of the objects ([Embedding panel](#embedding-panel)). All modes |

### Arranging panels

- Drag a panel by its header and resize it from its corner. **Even split** evens the grid. The
  maximize control fills the grid with one panel; **Restore layout** undoes it.
- Right-click a panel for the hovered point's details (track, timepoint, class, value, scene,
  object) and its **Panel config**: chart type, X, Y, Color by and binning for that panel only.
  **Follow rail** makes the panel follow the rail's axes again.

### Plate map panel

The plate is laid out from `Metadata_Well` (any format from 6 to 1,536 wells), or as a scene
grid when the project has no well metadata. Each tile is one statistic, aggregated object →
site (scene) → well:

| Statistic | Tile value |
|---|---|
| Objects | Objects per well |
| Median, Mean | Median or mean of a feature over the well's site values |
| CV % (within site) | Median over the well's sites of the within-site CV |
| Class % | Share of classified objects in one class |
| Positive % | Share of objects above a typed threshold, or the 90th percentile of the shown objects when left blank |

Hovering a tile shows its object and site counts and its robust z across the plate. Tiles at
or above **Outline outliers at |robust z| ≥** (default 3) are outlined. The colour-scale menu
picks the scale, reverses it and clips it to the 2–98th percentile.

Clicking a tile selects its scene in the rail; clicking it again returns to All scenes. The map
always covers the whole plate: the scene and track filters do not apply to it, every other
filter does.

### Embedding panel

The panel embeds objects in 2D with **PCA**, **UMAP**, **PaCMAP** or **t-SNE**. A method whose
library is missing is disabled with the install hint.

| Setting | Options |
|---|---|
| Features | **All numeric**, **Families** (feature families) or **Custom** |
| Scope | **All scenes** or **Current scene**. A tracked project with several scenes opens on the current scene |
| Unit | **Object**; **Track (median per track)** on tracked projects; **Site (median per scene)** with several scenes |
| Max objects | The sample cap: PCA 1,000,000; UMAP 100,000 (up to 500,000); PaCMAP 50,000 (up to 200,000); t-SNE 20,000 (up to 50,000) |
| Colour by | Any category; the predicted class by default |
| Neighbours, Min dist (UMAP); Perplexity (t-SNE) | 15, 0.1; 30 |
| Balance feature categories | On: each feature is weighted so that a large family (e.g. 84 Zernike moments) counts like one category |
| Deterministic layout (slower) | Seeds UMAP; seeding makes it single-threaded |
| Hide filtered-out points, Embed filtered objects only | See below |

Before embedding, features are scaled to robust z (median and MAD) clipped at ±5, features
correlated above |r| = 0.9 with a kept feature are dropped, and the nonlinear methods start
from the first 50 principal components. Identifiers, positions and tracking statistics (except
with the Track unit) are left out. The **Features** tab lists what was kept and dropped, and why.
**Variance** is the scree plot; **Loadings** shows the top loadings of a component and the
share of each feature category.

PCA computes as soon as the panel opens. The other methods start on **Compute**, show their
progress, and run off the window so it stays usable. The first UMAP or PaCMAP in a session
compiles first (about 20–30 s). Maps are cached in `.data_viewer/cache/embeddings/` (a
per-user folder when the project is read-only) and reused at once.

Filters never recompute the map. Objects the filters exclude turn grey, or disappear with
**Hide filtered-out points**. To embed only the filtered objects, tick **Embed filtered
objects only**.

A box or lasso on the map selects objects ([Selecting objects](#selecting-objects-and-napari)).
**Export selection CSV** downloads them, **Clear selection** clears the selection the map
made, and clicking one point enables **Show in napari**.

---

## Selecting objects and napari

| Gesture | Effect |
|---|---|
| Box or lasso on a 2D chart, an extra chart panel or the embedding map | Selects those objects: a chip `Selection: n objects · <source>` appears and the views show only those objects. On tracked data the tracks are also set in **Tracks** |
| Click a point | Isolates that track (tracked data); napari is not opened |
| Double-click a point | Focuses napari: on the track (tracked data), or on the object's label, centred and zoomed (untracked data, 3D charts included). Under All scenes it opens the point's own scene |
| **Visualize in napari** | Sends the selected tracks, or the single selected untracked object |
| Embedding map: click a point, then **Show in napari** | Focuses that object; works under All scenes because the point carries its scene |
| Double-click a track in napari | Selects it in the viewer |

- A selection keeps at most 10,000 objects; a notice says when it was capped, and the chip
  counts every object drawn round (`10,000 of 69,438 objects (capped)`).
- napari shows one scene at a time. Under **All scenes** the napari button is disabled, and a
  double-click opens the scene of the point clicked; a point that names no scene (a 3D track
  centroid) asks you to pick a scene first.
- The selection chip's **×** clears the selection.
- One napari window is reused per viewer session.

---

## Curve fits

The curve-fit card under the grid fits models to the data on screen. Every chosen model is
fitted, the eligible ones are ranked by AICc, and the best one per group is drawn solid (others
dashed, LOWESS dotted) with confidence bands in the group's colour.

### Fit modes

| Mode | Fits | Use for |
|---|---|---|
| **Selection** | The box- or lasso-selected points of the main chart (scatter, line, line+markers, trellis), or **All filtered objects** of the chart's scene (up to 100,000). **Reduce**: each point, count, median or mean Y per X. **Groups**: pooled, or one fit per Color-by value (up to 100 groups) | Relations between two features; trends in a selection |
| **Dose-response** | Per-well readouts over every scene against dose, one curve per compound | EC50/IC50 on a dosed plate |
| **Time course** | Growth models on objects or median Y per frame, or one model per track | Growth rates, doubling times, per-track slopes |

The card follows the chart: it switches to Dose-response on a dose-response chart, to Time
course on a chart over time, and to Selection otherwise, unless you picked a mode by hand.
Dose-response needs a dose column; Time course needs more than one timepoint.

A Selection fit belongs to its view: changing the scene, chart type, X, Y, filters or
classifier run (or, for per-group fits, the Color by column) clears it. A dose-response fit
spans every scene. A time-course fit is drawn on charts over time.

### Models

| Model | Equation | When to use it |
|---|---|---|
| No effect (constant) | y = c | The null model every curve is tested against |
| Linear | y = intercept + slope·x | A steady change; the slope is in Y units per X unit |
| Polynomial (2nd, 3rd order) | y = c0 + c1·x + c2·x² (+ c3·x³) | A curved trend with no mechanism behind it |
| Power law | y = a·x^b | Scaling between two sizes (x > 0) |
| Log-linear | y = a + b·log10(x) | A change per tenfold step of x (x > 0) |
| Exponential | y = a·exp(k·(x − x0)) | Unchecked growth or decay; gives the doubling or half time ln2/\|k\| |
| Exponential to plateau | y = plateau − (plateau − y0)·exp(−k·(x − x0)) | Recovery or saturation towards a level |
| Michaelis-Menten (Emax) | y = vmax·x/(km + x) | A saturating response on a linear dose |
| 4PL (Hill) | y = bottom + (top − bottom)/(1 + 10^((logEC50 − log10 x)·hill)) | The standard dose-response on log dose |
| 3PL (Hill slope ±1) | 4PL with the slope fixed at ±1 | Dose-response with few doses |
| 5PL (asymmetric Hill) | 4PL with an asymmetry term | Asymmetric dose-response; needs at least 7 doses |
| Boltzmann sigmoid | y = bottom + (top − bottom)/(1 + exp((v50 − x)/slope)) | A sigmoid on a linear x axis (not a dilution series) |
| Logistic growth | y = K/(1 + ((K − n0)/n0)·exp(−r·(t − t0))) | Growth that levels off at a capacity K |
| Gompertz growth (Zwietering) | y = A·exp(−exp(mu·e/A·(lag − t) + 1)) | Growth with a lag phase: maximum rate mu, lag |
| LOWESS smoother | (no equation) | A trend without a model; not ranked |

Each mode starts from its own set: Selection linear, polynomial 2nd and LOWESS; Dose-response
constant, 4PL and 3PL; Time course constant, linear, exponential, logistic and Gompertz. A
model list you changed by hand is kept when the mode changes.

| Switch | Effect |
|---|---|
| Best by AICc only | Draws only the best model of each group |
| CI bands | The curve's confidence band |
| Residuals | A residual plot |
| Robust | A robust (soft-L1) fit that down-weights outliers |
| Exclude outliers | Drops points with \|robust z\| > 3 and refits |
| Wald CI / Bootstrap CI | Bootstrap resamples the points (wells in dose-response); used up to 24 fits, Wald above |

### Reading the results

- **Ranking.** Only eligible fits are ranked: converged, at least k + 3 points and k + 1
  distinct x values for k parameters. **ΔAICc** is the distance from the best model and
  **Weight** its Akaike weight. When models are within 2 AICc, the one with fewer parameters
  is chosen and flagged `indistinguishable`.
- **p(effect)** is an F-test of the model against the constant. Above 0.05 the fit is
  flagged `no_dose_effect` and no EC value is reported.
- **EC50** comes with an asymmetric confidence interval. With molar doses, pEC50 is reported
  too.

The results table lists, per group and model: n, the headline value (EC50, rate, slope), every
parameter with its CI and unit, R², AICc, ΔAICc, weight, p(effect) and the flags (hover a flag
for its sentence). The best model is starred.

| Flag | Meaning |
|---|---|
| `zero_dose_used_as_asymptote` | Vehicle (dose 0) points were used as the zero-dose plateau |
| `zero_dose_excluded` | Dose-0 points were left out: the model needs x > 0, or the vehicle plateau is switched off |
| `x_out_of_domain` | Points with negative x were left out |
| `ec50_extrapolated` | The EC50 lies outside the tested doses |
| `ec50_ambiguous` | The EC50's CI is wider than the dose range, or could not be estimated |
| `param_at_bound` | A parameter stopped at the edge of its range: the data do not pin it down |
| `plateau_not_reached` | The data reach less than 90% of the fitted plateau |
| `step_like_hill` | Hill slope steeper than ±5: often too few doses near the EC50, or a batch step between doses |
| `too_few_doses` | Too few distinct x values to rank this model |
| `too_few_points` | Too few points to rank this model |
| `no_dose_effect` | Not better than a flat line; no EC values reported |
| `nonrandom_residuals` | Points are not scattered randomly around the curve (runs test): the shape may be wrong |
| `outliers_excluded` | Outliers were excluded and the curve refitted |
| `orientation_swapped` | Bottom and top were swapped so bottom ≤ top; a falling response has a negative slope |
| `confounded_with_batch` | Each dose comes from one plate, batch or session: a dose effect cannot be told from a batch effect ([Batch QC](#batch-qc)) |
| `did_not_converge` | The fit failed; the message names a remedy |
| `unidentifiable` | Not every parameter could be estimated |
| `log_spaced_x` | x looks like a dilution series: a 4PL on log dose fits such data better than a Boltzmann |
| `indistinguishable` | Other models fit about as well; the simplest was chosen |
| `different_points` | Fitted on a different set of points from the other models, so not ranked against them |
| `bootstrap_unstable` | Fewer than 80% of the bootstrap resamples converged; Wald intervals are shown |

### Dose-response and the plate map

Fitting single objects would be pseudoreplication: every object in a well shares its dose. The
dose-response chart and fits therefore aggregate objects to sites (scenes) and sites to wells.
Without `Metadata_Well`, each scene is one point and the chart badge says so.

**Doses.** The dose column is a `Metadata_*` column such as `Metadata_Concentration`, from a
plate map or from the features run's plate metadata. Values like `10 uM`, `10 µM`, `1e-6 M`
and `100nM` are parsed; molar doses are shown in µM. Mass units (`mg/mL`) and `%` are separate
families that cannot be mixed in one column. `DMSO`, `vehicle`, `mock`, `untreated`, `PBS`,
`medium` and `water` are dose 0.

**The chart.** A log dose axis; the vehicle wells sit at the left behind an axis break under a
`vehicle` tick, and positive controls one dilution step above the top dose under `poscon`.
Each compound shows its wells as markers and the per-dose mean ± SD as a line.

**The fit card in Dose-response mode.**

| Control | Options |
|---|---|
| Dose column | A `Metadata_*` dose column; `Metadata_Concentration` is preferred |
| Group by | One curve per value, `Metadata_Compound` by default; `(none)` for one curve |
| Readout per well | **Median Y** (default), **Mean Y** or **Objects** |
| Normalise | **None**; **% of vehicle**; **% inhibition** = 100 × (vehicle − value)/(vehicle − positive control); **Robust z vs vehicle**. Per plate when `Metadata_Plate` exists |
| Vehicle as zero-dose plateau | On: vehicle wells anchor each curve's zero-dose end |

Vehicle wells are dose 0, or wells whose `Metadata_control_type` is `negcon`. `poscon` wells
are used for normalisation only.

**The plate-map editor.** **Edit plate map…** in the Data section opens a grid with one row
per scene:

- Tick rows (shift-click a second box to tick a range).
- **Assign to ticked scenes**: Compound, Conc. with its unit (nM, uM or mM; stored in µM),
  Role, Replicate group and Plate, then **Apply to ticked**. **Clear ticked** blanks them.
- **Roles**: Vehicle (`vehicle`, written as concentration 0), Negative control (`negcon`),
  Positive control (`poscon`) and Sample (`trt`), stored in `Metadata_control_type`.
- **Dilution series**: Top conc., unit, Fold dilution (default 3), Steps (blank: every ticked
  scene), Compound and the order (**Scene order**, **Along plate rows**, **Down plate
  columns**), then **Fill ticked**.
- **Upload CSV** and **Download CSV**.
- **Save** checks the map and writes `<project>/.data_viewer/plate_map.csv`. The viewer
  rebuilds its table without a restart: the new `Metadata_*` columns appear in Colour, X and
  the category filters, and the dose-response chart becomes available.

The file has one row per scene, in the format a features run reads as
`feat_plate_metadata_csv`, so the same map can be passed to a headless run.

### Time-course and per-track fits

| Setting | Options |
|---|---|
| Fit | **Per frame** or **Per track** |
| Per frame: readout | **Objects**, **Median Y** or **Mean Y** per frame |
| Per frame: groups | **None**, **Color by** or **Scene** |
| Per track: min points per track | Default 4 (at least 3); shorter tracks are left out. Up to 5,000 tracks |
| Per track: histogram | **Linear slope**, **Exponential rate k**, **Doubling time** or **Linear R²** across tracks |

Rates and doubling times are in the rail's **X units** (frames, minutes or hours), so set the
**Timelapse interval** when the project did not record one. Per-track results appear as a
table and a histogram; their curves are kept for the export and not drawn on the chart.

Logistic and Gompertz fits on data that has not levelled off are flagged
`plateau_not_reached` or `param_at_bound`; prefer the exponential or linear model there.

### Results and exports

| Button | Output |
|---|---|
| **CSV** | The results table, one row per group (or track) and model, downloaded through the browser |
| **Export** | A zip, also written to `<project>/visualizations/exports/curve_fits_…/`: `README.txt` (methods, results, provenance), `fits.csv`, `points.csv` (or `wells.csv` for dose-response), `prism_xy.csv` (a GraphPad Prism XY table), `curves.csv` (fitted curves with bands) and `settings.json` |
| **Clear fit** | Removes the fits |

The card's settings (not its results) are saved with views.

---

## KPIs

The strip at the top shows the current mode's cards over the filtered objects. **Objects** is
always first; its sub-line says how many objects the filters and QC rules hide. The caption
names the scope (`Plate KPIs · all 25 scenes`) and the frame interval (`Δt 5 min/frame`, or
`Δt not recorded`). Hover a card for its definition.

| Mode | Cards |
|---|---|
| Tracking | Objects; Tracks (per scene); Divisions (parents with two or more daughters); Mean track length (frames, and time with an interval); Full-movie tracks (present from the first to the last shown timepoint); Objects first → last (with a doubling time when the interval is known); Median Y |
| Timelapse | Objects; Timepoints; Objects / frame; Fold change (objects at the last over the first timepoint); Y trend (slope of the per-frame median Y); Class shift (share of the focus class, first vs last timepoint) |
| Plate | Objects; Wells (or Scenes), with the low-count ones (under 20% of the median count); Objects / well with the between-well CV (warns above 30%); Median Y; Class mix; Positive %; Z′ |
| Single | Objects; Median Y; Class mix; Positive %; Low confidence (classified objects below 0.6 confidence) |

Rates and durations appear only when the project recorded `frame_interval_min` in
`configs/processing_parameters.csv` or you typed an interval in the rail.

**KPI settings** (the gear on the strip):

- **Cards shown in this mode**.
- **Positive % and Z′** (timelapse, plate and single modes): **Marker feature**, **Threshold**
  with `>` or `<`, or **Auto: 99th percentile of the negative controls**; **Controls are**
  scenes you pick or the values of a category column; **Negative controls** and **Positive
  controls**; **Z′ compares** median Y, positive % or the focus class % per group.
- **Focus class** for the class cards; default the most frequent class.

Z′ = 1 − 3(σp + σn)/|μp − μn| over the per-group values: 0.5 or more is excellent, 0 to 0.5
marginal, below 0 overlapping. It is a per-group statistic without a plate-position model, not
a full assay QC. The settings are saved in `.data_viewer/viewer_settings.json` and with each saved
view: loading a view, opening the saved default or a view Claude applies brings them back.

---

## Saved views

**Views & export** in the header holds the saved views:

| Action | Effect |
|---|---|
| **Save preset** | Saves the panels, layout, axes, colours, binning, filters (feature and category rows included), plate-map and embedding panel settings, KPI settings and fit-card settings under a name, in `<project>/.data_viewer/presets.json` |
| **Load preset**, **Delete** | Restores or deletes the picked view. The list is read each time the page loads, so a view saved in another window or by Claude is there after a reload |
| **Set as default for this mode** | Opens this view on the next launch in this mode |
| **Export to file**, **Import from file** | Shares a view as a `.json` file (written to the exports folder) |

A view saved by an older Data Viewer loads with its QC rules reset, and a notice says so. A
view whose columns the project lacks drops them, with a note.

---

## Exports

Unless noted, files go to `<project>/visualizations/exports/` (in a comparison, the
comparison's own folder) and are also downloaded. Files over 200 MiB stay in the folder and
the export banner names their path. Downloads work in the native window as in a browser.

| Export | Where to find it | Contents |
|---|---|---|
| Chart HTML, PNG, SVG | Rail → Chart → Export chart | The main chart. HTML embeds plotly.js and opens offline; PNG and SVG need kaleido (and Chrome for kaleido 1.x) |
| Filtered objects · all columns | Views & export | Every object the filters keep, every column, no row cap; CSV or Parquet. **As filtered**, or **All scenes** with the other filters |
| Per-well / per-scene summary | Views & export | One row per well (per scene without wells), over every scene with the other filters: object count and each feature's median, mean, SD and quartiles. In a comparison, the project comes first |
| Class fractions per well / scene | Views & export | Each class's count and share of the classified objects |
| Snapshot (HTML) | Views & export | The whole view in one offline HTML file: every chart panel, table panels' first 200 loaded rows, the active filters in words, the KPI cards and the view config. Prints to PDF from the browser |
| Snapshot (zip) | Views & export | The HTML plus each panel's figure JSON, `filters.txt`, `kpis.csv`, `view_config.json` and `manifest.json` |
| Table: All rows | Table panel | Every filtered row with that table's columns |
| Table: Loaded rows | Table panel | The rows the table holds; browser download only |
| Curve fits | Fit card | See [Results and exports](#results-and-exports) |
| Embedding selection | Embedding panel | `embedding_selection.csv`; browser download only |
| Outliers | Rail → Quality control | `qc_short_tracks_<time>.csv` and `qc_outlier_rows_<time>.csv` |
| MP4 | Rail → Tracks | One track's movie; runs in the background |
| Lineage QC | Lineage panel | `<project>/lineage_qc/` |

Data and snapshot exports run in the background; the banner reports when each is ready.

---

## Batch QC

Batch QC measures how much each group of features differs between batches (instruments,
acquisition dates, projects or scenes), says whether imaging or the samples cause it, and
recommends what to do. It is in three places: the **Batch QC** drawer in the viewer, the
**QC report** section on the Visualize page (under the Data Viewer block, **Build QC report**),
and the `bfs qc_report` command. They run the same engine.

### The drawer

1. **Projects**: the current project plus any others with a features table (paste a folder
   path to add one). **Saved comparison** reopens a saved set; **Name** and **Save** store the
   current one as a workspace (`bfs data_viewer --workspace <name>` reopens it). After
   **Update comparison** changes the window's projects, the drawer preselects the new ones.
2. **Feature table (preprocessing chain)**: one chain for every project. A non-denoised chain is
   preferred for intensities.
3. **Batches**: **Instrument + date** (harvested from the files; falls back to one project = one
   batch, and to one scene = one batch for a single project), **One project = one batch**, or
   **Metadata columns** you name. **Biology columns to protect** are checked for confounding
   and kept by corrections; a control column and label are optional. **Read instrument and
   channel settings from the source files** is slow over the network.
4. **Thresholds**: the rubric cut-offs (below).
5. **Run batch QC**. The results show the overall grade, each feature group's grade with the
   numbers and cut-offs that produced it, the batch mixing, the design (bridge wells and
   confounding), the recommendations and the before/after numbers of every correction tried.
6. **Export HTML report** writes the report to a new folder (a zip beside it); **Download
   .zip** downloads it. A correction recommendation has a **Write corrected table** button.

### Feature groups and grades

Features are grouped by name into `intensity:C<n>` (one group per channel, texture included),
`morphology`, `density` (neighbour distances) and `tracking`. Identifiers and positions are
left out.

| Number | Meaning | mild / moderate / severe from |
|---|---|---|
| eps2 | Kruskal-Wallis ε² of each feature across batches (share of rank variance batch explains); the group uses the median over its features | 0.01 / 0.06 / 0.14 |
| Batch-classifier skill | How well a classifier tells the batches apart from the group's features (0 = chance) | 0.10 / 0.30 / 0.60 |
| Unit ω² | Batch against the well-to-well (or scene-to-scene) variation inside each batch | 0.10 / 0.25 / 0.50 |

A group's grade (none, mild, moderate, severe) is the worse of its eps2 grade and its
classifier-skill grade; a value at a cut-off takes the higher grade. Unit ω², PCA batch R²
and iLISI (1 = batches fully mixed among neighbours) are reported but do not set the grade.
The cut-offs are defaults and editable; the report prints each grade next to its number and
cut-off. Effect sizes are used, never p-values: with thousands of cells every difference is
significant.

### Attribution

| Verdict | When |
|---|---|
| Technical batch effect, confirmed by bridge wells | A well imaged in two batches shifts too |
| Between wells, not technical | Bridge wells agree across batches while the batches differ: the wells differ (density, plate position), not the imaging. A correction would remove a real difference |
| Likely technical | No bridge well, and batch is not confounded with biology (Cramér's V below 0.3) |
| Cannot be attributed | No bridge well, and batch goes with biology (Cramér's V 0.3 or more) or there is no biology column to check. No automatic correction |
| No batch effect | No shift between batches |

A well imaged in two or more batches (a bridge) is the only evidence that separates a technical
shift from a difference between samples. Re-image one control well in every session and on
every microscope.

### Recommendations and corrections

Recommendations come in order, upstream fixes first: a confounded design, preprocessing that
differs between batches, black-reference differences, features that are missing or constant
in a batch, batches too small to correct, then a feature correction per technical intensity
group, segmentation drift (re-segment; features cannot repair masks) and between-well groups
(no correction).

Each candidate correction is applied to the QC sample and the group measured again. A
correction that removes the per-feature shift but makes batches more separable, or removes
biology, is not ranked. The methods are `robust_z`, `control_robust_z`, `ratio_median`,
`ratio_control`, `quantile`, `combat` (in-house ComBat), `sphering` and `harmony`. Harmony is
GPL: it is recommended only when batches stay separable after the best feature-level
correction, and `bfs batch_correct` runs it only with `bfs2[harmony]` installed.

### Batch QC from the command line

```bash
bfs qc_report "D:\plates\P1"                                # one project: per-scene QC
bfs qc_report "D:\plates\P1" --project_roots "D:\plates\P1;D:\plates\P2" \
    --qc_chain BROffsetCorrected_Crop --output_dir "D:\reports"
bfs batch_correct "D:\plates\P1;D:\plates\P2" --method quantile --group intensity:C0 \
    --chain BROffsetCorrected_Crop --batch_column dataset_id
```

`bfs qc_report` prints the overall grade and the top recommendation; a recommended correction
comes with its `bfs batch_correct` command. See
[CLI usage](cli.md#batch-effect-qc-across-projects) for every setting.

### Where the files go

| Written by | Output | Default location |
|---|---|---|
| Drawer: Export HTML report | `report.html` and tables, plus a zip | `~/.bfs2/data_viewer/workspaces/<name>/batch_qc_reports/<time>/`, or a folder you type |
| Drawer: Write corrected table | `features_corrected.parquet` and `provenance.json` | `~/.bfs2/data_viewer/workspaces/<name>/batch_corrected/<time>_<method>/` |
| `bfs qc_report`, Visualize → QC report | `qc_report_<label>_<time>/`: `report.html`, `report.json`, `provenance.json`, `request.json`, CSV tables | `<first project>/qc_reports/`, unless `--output_dir` (or the panel's folder) points elsewhere |
| `bfs batch_correct` | `<time>_<method>/features_corrected.parquet` and `provenance.json` | `~/.bfs2/data_viewer/workspaces/<workspace>/batch_corrected/` |

The drawer writes nothing into a project unless you type a report folder inside one;
`bfs qc_report` writes only its report folder. No QC output may go inside a project's
`features/` folder: the request is refused. Parquet copies
of CSV feature tables are cached under `~/.bfs2/cache/data_viewer/batch_qc`. A corrected
table records its inputs, the fitted parameters per batch and the metrics before and after; it
never replaces the project's features.

---

## Asking Claude about a view

**Ask Claude** in the header opens a box with an optional question, **Attach the charts as
images** and **Send to Claude**. Claude receives the view mode, the scene, the filters, the
panels, the KPI cards and up to four charts as images, and answers in BFS2's Claude panel (on
Home or in the Claude window) on that project.

The question is saved under `<project>/.bfs_assistant/viewer_inbox/`. If BFS2 is not open on
the project, the box says so: start BFS2 on it within 15 minutes and the question is picked up,
or ask from a terminal with the command the box shows. A comparison window cannot ask: BFS2's
Claude panel answers one project's viewer, so the box says to ask from that project's own viewer.
Each question is signed with a key in your home folder (`~/.bfs2/assistant/`), so BFS2 answers
only questions sent by a Data Viewer running under your account on the same computer: a question
anyone else puts in a shared project folder, or one edited after it was sent, is ignored and
logged as a warning.

| Claude can | Tools |
|---|---|
| Read the open viewer's view: mode, scene, chart, filters (every feature and category row), panels, and the selected tracks or objects, and draw the main chart | `bfs_viewer_state` |
| Change the view: the mode, chart type, X, Y, colour, scene (`all` for All scenes), classes, timepoints, feature and category filter rows (value or percentile, inverted, keeping missing values), added panels, selected tracks, or a saved preset | `bfs_set_viewer_view` |
| Open the viewer, only when your message asks for it | `bfs_open_data_viewer` |
| Describe, list, query and QC-check the feature tables; compare groups or projects | `bfs_describe_features`, `bfs_list_features`, `bfs_query_features`, `bfs_qc_checks`, `bfs_compare_groups`, `bfs_compare_projects` |
| Draw plots and fit curves from the tables | `bfs_plot`, `bfs_fit_curve` |
| Run and explain batch QC | `bfs_batch_effect_report`, `bfs_recommend_normalization`, `bfs_export_qc_report` |

Claude changes the view only when you asked to see something there. Before a change it saves
your view as a preset named `Before Claude <time>` (the last five are kept) and saves its
own as `Claude: <name>`; load the "Before Claude" preset to undo. Only the controls it names
change; your other filters stay. With no viewer open, the change is saved as a preset only.
The data and plot tools never change the project's tables; their first read of a project
caches a parquet copy in its `.data_viewer/cache/`.

---

## Files the viewer writes

| Path | Contents |
|---|---|
| `<project>/.data_viewer/presets.json` | Saved views |
| `<project>/.data_viewer/viewer_settings.json` | The chosen view mode and KPI settings |
| `<project>/.data_viewer/filter_sets.json` | Saved filter sets |
| `<project>/.data_viewer/plate_map.csv` | The plate map from the editor |
| `<project>/.data_viewer/cache/` | Parquet copies of the merged table and of CSV feature tables, and embedding maps. A per-user folder under `~/.bfs2/cache/data_viewer/` when the project is read-only. Never under `features/` |
| `<project>/visualizations/exports/` | Exports |
| `<project>/lineage_qc/` | Lineage QC reports |
| `<project>/.napari_ipc/<session>/` | The link between the viewer, napari, BFS2 and Claude |
| `<project>/.bfs_assistant/viewer_inbox/` | Questions sent with Ask Claude |
| `<project>/logs/` | The viewer's log |
| `~/.bfs2/data_viewer/workspaces/<name>/` | A comparison's presets, logs, exports, QC reports and corrected tables |

---

## Known limitations

- The scene picker takes one scene or All scenes, not a list of scenes.
- 3D charts have no box or lasso selection (use the zone).
- Snapshots list the plate-map and embedding panels without their figures.
- After saving a plate map, loading a view or switching mode in the same session can fall back
  from the dose-response chart to a box chart; relaunch the viewer.
- In a comparison, a workspace's batch overrides are used by Batch QC but not by the viewer's
  colours and filters.
- In a comparison, the Lineage QC export finds no lineage data; export it from each project's own
  viewer.

---

## How it works

```
Streamlit (Visualize page)                Data Viewer process (native window)
  data_viewer_panel  ── starts ──────────▶  bfs2.ui.dashboard.launch
      │  writes dashboard commands             │  Dash app (build_dash_app)
      ▼                                        │  TrackDataStore (DuckDB)
  .napari_ipc/<session>/  ◀── heartbeats ──┐   │
      ▲  napari_command.json               │   ▼  double-click → write_napari_command
      │                                    └─ napari (launch_napari + poll)
   napari window  ◀──────────────────────────────┘
```

- One DuckDB view joins the features table, the tracking table of each scene's newest run and
  the predictions on `(scene, object_id, timepoint)`, plus the plate map and harvested scene
  metadata. A features table with no `timepoint` column (a single-timepoint plate) joins the
  predictions on `(scene, object_id)` and no tracking. A comparison stacks the projects with a
  `dataset_id` column.
- The viewer and napari talk through atomic files in `.napari_ipc/<session>/`; liveness is
  judged by heartbeat age, so a window survives app reruns and is relaunched only when gone.

| Module | Role |
|---|---|
| `bfs2.analytics.track_data`, `store_filters`, `store_queries`, `multi_store` | The table, filters and queries |
| `bfs2.analytics.track_plots`, `dist_agg`, `plate_plots`, `embedding`, `embedding_plots` | Figures and embeddings |
| `bfs2.analytics.curve_fits`, `dose_response`, `curve_fit_export`, `plate_map` | Curve fits, dose-response and the plate map |
| `bfs2.analytics.viewer_kpis`, `table_export`, `view_snapshot` | KPIs and exports |
| `bfs2.analytics.batch_qc` | Batch QC engine, corrections and report |
| `bfs2.ui.dashboard.*` | The Dash app: one module per area (rail, panels, filters, fit card, ...) |
| `bfs2.ui.streamlit_app.pages.data_viewer_panel` | The launcher on the Visualize page |
| `bfs2.visualization.ipc`, `napari_launch`, `track_movie` | The napari link and the MP4 export |

---

## Troubleshooting

- **"No features table found"** in the launcher: run Feature Extraction (and ideally
  Tracking and Classification) so `features/` exists under the project.
- **No `predicted_class` to colour by**: no classifier run was found; run classification or
  colour by another column.
- **The window does not appear**: pywebview has no backend on this machine. Open the
  advertised `http://127.0.0.1:<port>` in a browser, or install a webview backend.
- **napari did not filter**: check that napari was opened from this viewer, that a single scene
  is selected, and that `.napari_ipc/<session>/` is writable.
- **PNG/SVG export fails**: install kaleido, and Google Chrome for kaleido 1.x. HTML export
  always works.
- **UMAP takes long the first time**: the first UMAP or PaCMAP in a session compiles first;
  later maps of the same settings come from the cache.
- **The dose-response chart is disabled**: it needs a `Metadata_*` column named like a dose.
  Add concentrations with **Edit plate map…**.
- **Counts changed after an update**: views saved by older viewers load with their QC rules
  reset, and the outlier rule is now off by default; check the QC badge and the chips.
