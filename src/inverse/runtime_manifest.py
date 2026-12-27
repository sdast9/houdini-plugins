"""Named source sections. The headless worker ends immediately before msh_parser."""
ASSET_TAG = "inverse"
TYPE_NAME = "stevenabramowitch::dev::PolyFEMInverse::1.0"
PARTS = [
    ("vtu_parser", ("common", "vtu_parser.py")),
    ("protocol", ("inverse", "runtime", "protocol.py")),
    ("geometry", ("inverse", "runtime", "geometry.py")),
    ("indentation", ("inverse", "runtime", "indentation.py")),
    ("mechanics", ("inverse", "runtime", "mechanics.py")),
    ("sensors", ("inverse", "runtime", "sensors.py")),
    ("study", ("inverse", "runtime", "study.py")),
    ("forward", ("inverse", "runtime", "forward.py")),
    ("search", ("inverse", "runtime", "search.py")),
    ("report", ("inverse", "runtime", "report.py")),
    ("worker", ("inverse", "runtime", "worker.py")),
    ("msh_parser", ("common", "msh_parser.py")),
    ("hex_quality", ("common", "hex_quality.py")),
    ("sop_msh_writer", ("common", "sop_msh_writer.py")),
    ("domain", ("fields", "runtime", "domain.py")),
    ("capture", ("inverse", "runtime", "capture.py")),
    ("examples", ("inverse", "runtime", "examples.py")),
    ("jobs", ("inverse", "runtime", "jobs.py")),
    ("view", ("inverse", "runtime", "view.py")),
    ("inspector", ("inverse", "runtime", "inspector.py")),
]
