# Plugins

BFS2 ships with seven example plugins under `bfs2/plugins/`. Each one is
auto-discovered by the GUI and CLI; see the [Plugin System](../PLUGINS.md)
guide for how to write your own and where outputs are written.

## Bundled plugins

| Plugin | Module | Reference |
|--------|--------|-----------|
| Threshold Filter | `plugin_threshold_filter.py` | [Plugin System → Threshold Filter](../PLUGINS.md#1-threshold-filter-plugin_threshold_filterpy) |
| Mask Overlay Export | `plugin_mask_overlay_export.py` | [Plugin System → Mask Overlay Export](../PLUGINS.md#2-mask-overlay-export-plugin_mask_overlay_exportpy) |
| Cell Sorting Kinetics | `plugin_cell_sorting_kinetics.py` | [Plugin System → Cell Sorting Kinetics](../PLUGINS.md#3-cell-sorting-kinetics-plugin_cell_sorting_kineticspy) |
| Spheroid Fluidization Metrics | `plugin_spheroid_fluidization.py` | [Column reference](spheroid_fluidization_metrics.md) |
| Spheroid Thickness Metrics | `plugin_spheroid_thickness.py` | [Column reference](spheroid_thickness_metrics.md) |
| Epithelium Thickness | `plugin_epithelium_thickness.py` | [Plugin System → Epithelium Thickness](../PLUGINS.md#6-epithelium-thickness-plugin_epithelium_thicknesspy) |
| Spheroid Migration Null Model | `plugin_spheroid_null_model.py` | [Plugin System → Spheroid Migration Null Model](../PLUGINS.md#7-spheroid-migration-null-model-plugin_spheroid_null_modelpy) |

## Column references

Plugins that emit tabular output have a dedicated column-reference page
that documents every CSV/Parquet field, units, and provenance:

- [Spheroid Fluidization Metrics](spheroid_fluidization_metrics.md)
- [Spheroid Thickness Metrics](spheroid_thickness_metrics.md)

The remaining bundled plugins (Threshold Filter, Mask Overlay Export, Cell
Sorting Kinetics, Epithelium Thickness, Spheroid Migration Null Model) write
image, array or single-CSV outputs whose columns are self-describing; their
widgets and outputs are documented inline in the
[Plugin System guide](../PLUGINS.md#included-example-plugins).

## Writing your own plugin

See the [Plugin System](../PLUGINS.md) guide for the `BFS2Plugin` base
class, the widget schema, and the auto-discovery rules used by both the
Streamlit GUI and the CLI.
