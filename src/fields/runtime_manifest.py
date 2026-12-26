"""Self-contained sections for the fields and flow OBJ."""
ASSET_TAG = "fields"
TYPE_NAME = "stevenabramowitch::dev::PolyFEMFields::1.0"
PARTS = [
    ("msh_parser", ("common", "msh_parser.py")),
    ("hex_quality", ("common", "hex_quality.py")),
    ("sop_msh_writer", ("common", "sop_msh_writer.py")),
    ("vtu_parser", ("common", "vtu_parser.py")),
    ("domain", ("fields", "runtime", "domain.py")),
    ("boundaries", ("fields", "runtime", "boundaries.py")),
    ("problem", ("fields", "runtime", "problem.py")),
    ("runner", ("polyfem", "runtime", "80_runner.py")),
    ("workflow", ("fields", "runtime", "workflow.py")),
    ("measurements", ("fields", "runtime", "measurements.py")),
    ("optimization", ("fields", "runtime", "optimization.py")),
    ("fit_launch", ("fields", "runtime", "fit_launch.py")),
    ("fit_results", ("fields", "runtime", "fit_results.py")),
    ("fit_chart", ("fields", "runtime", "fit_chart.py")),
    ("fit_export", ("fields", "runtime", "fit_export.py")),
    ("display", ("fields", "runtime", "display.py")),
    ("vectors", ("fields", "runtime", "vectors.py")),
    ("samples", ("fields", "runtime", "samples.py")),
]
