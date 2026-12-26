import hou
import os
import shutil

node = kwargs["node"]
node.setColor(hou.Color((0.18,0.52,0.55)))
binary = (os.environ.get("POLYFEM_BIN","").strip() or os.environ.get("POLYFEM_MECHANICS_BIN","").strip()
          or shutil.which("PolyFEM_bin"))
if binary:
    node.parm("polyfem_bin").set(binary)
