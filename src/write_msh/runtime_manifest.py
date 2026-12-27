"""Embedded Python for the standalone writeMSH SOP."""

ASSET_TAG = "write_msh"
TYPE_NAME = "writeMSH::2"
PARTS = [
    ("sop_msh_writer", ("common", "sop_msh_writer.py")),
    ("save", ("write_msh", "save.py")),
    ("hex_quality", ("common", "hex_quality.py")),
    # Keep existing section names stable for older scenes and diagnostics.
    ("msh_parser", ("common", "msh_parser.py")),
    ("preserve", ("write_msh", "preserve.py")),
    ("tagged", ("write_msh", "tagged.py")),
]
