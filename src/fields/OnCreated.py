import os
import hou

node = kwargs["node"]
node.setColor(hou.Color((0.20, 0.51, 0.58)))
binary = os.environ.get("POLYFEM_BIN", "").strip()
if binary:
    node.parm("polyfem_bin").set(binary)
