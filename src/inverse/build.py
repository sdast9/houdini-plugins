"""Build the self-contained PolyFEM Inverse Biomechanics OBJ in a private library."""
from pathlib import Path
import sys

import hou

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC/"common"))
import hda_build
import section_build
from inverse import parms, runtime_manifest

TYPE_NAME = runtime_manifest.TYPE_NAME
FILE_NAME = "object_stevenabramowitch.dev.PolyFEMInverse.1.0.hdanc"
LABEL = "PolyFEM Inverse Biomechanics 1.0"


def build(out_dir):
    with hda_build.build_transaction():
        obj = hda_build.new_asset("GeoObject", TYPE_NAME, LABEL, str(Path(out_dir)/FILE_NAME))
        switch = obj.createNode("switch", "study_view")
        switch.setPosition(hou.Vector2(0.,1.2))
        for i, label in enumerate(("SETUP", "PREDICTION")):
            sop = obj.createNode("python", label)
            sop.setPosition(hou.Vector2(-1.4+2.8*i,2.6))
            sop.parm("python").set(f"hou.pwd().parent().hdaModule().ib_geometry(hou.pwd(), {bool(i)})")
            switch.setNextInput(sop)
        switch.parm("input").setExpression('ch("../view_results")', hou.exprLanguage.Hscript)
        output = obj.createNode("null", "output")
        output.setInput(0,switch)
        output.setPosition(hou.Vector2(0.,-.2))
        output.setRenderFlag(True)
        measurements = obj.createNode("python", "MEASUREMENTS")
        measurements.setPosition(hou.Vector2(4.3,-.2))
        measurements.parm("python").set("hou.pwd().parent().hdaModule().ib_sample_geometry(hou.pwd())")
        tool = obj.createNode("python", "INDENTER")
        tool.setPosition(hou.Vector2(4.3,2.6))
        tool.parm("python").set("hou.pwd().parent().hdaModule().ib_probe_geometry(hou.pwd())")
        display = obj.createNode("python", "VIEWPORT")
        display.parm("python").set("hou.pwd().parent().hdaModule().ib_view(hou.pwd())")
        display.setPosition(hou.Vector2(4.3,1.2))
        display.setDisplayFlag(True)
        output.setRenderFlag(True)
        sections, metadata = section_build.build_runtime_sections(
            runtime_manifest.ASSET_TAG, TYPE_NAME, runtime_manifest.PARTS)
        definition = obj.type().definition()
        definition.updateFromNode(obj)
        definition.setParmTemplateGroup(parms.templates())
        for name, source in sections.items():
            definition.addSection(name, source)
        for name, file in (("OnCreated","OnCreated.py"), ("OnLoaded","OnLoaded.py"), ("Help","Help"),
                           ("Report.html","report.html"), ("Examples.json","examples.json")):
            definition.addSection(name, hda_build.read_source("inverse",file))
        for name in ("PythonModule","OnCreated","OnLoaded"):
            definition.setExtraFileOption(name+"/IsPython",True)
            definition.setExtraFileOption(name+"/IsScript",True)
        definition.addSection("Tools.shelf", hda_build.read_source("polyfem","sections","Tools.shelf"))
        definition.save(definition.libraryFilePath())
        group = definition.parmTemplateGroup()
        for folder in group.entries():
            if folder.type() == hou.parmTemplateType.Folder and folder.label() in ("Transform", "Render", "Misc"):
                group.hide(folder,True)
        definition.setParmTemplateGroup(group)
        definition.save(definition.libraryFilePath())
        return hda_build.commit_asset(obj)


if __name__ == "__main__":
    print("built:",build(SRC.parent))
