from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "public" / "assets" / "so100"
SCENE_PATH = ASSET_ROOT / "so100_tabletop.xml"
ROBOT_PATH = ASSET_ROOT / "so_arm100.xml"
OUTPUT_PATH = ASSET_ROOT / "assembled_scene.xml"

scene = ET.parse(SCENE_PATH).getroot()
robot = ET.parse(ROBOT_PATH).getroot()

option = robot.find("option")
if option is None:
    raise RuntimeError("SO-100 model is missing its physics options")
scene.insert(1, deepcopy(option))
asset = scene.find("asset")
robot_asset = robot.find("asset")
if asset is None or robot_asset is None:
    raise RuntimeError("Both scene and robot must define an asset section")
for child in robot_asset:
    asset.append(deepcopy(child))

defaults = scene.find("default")
robot_defaults = robot.find("default")
if defaults is None or robot_defaults is None:
    raise RuntimeError("Both scene and robot must define defaults")
for child in robot_defaults:
    defaults.append(deepcopy(child))

worldbody = scene.find("worldbody")
robot_worldbody = robot.find("worldbody")
if worldbody is None or robot_worldbody is None:
    raise RuntimeError("Both scene and robot must define worldbody")
base = deepcopy(robot_worldbody.find("body"))
if base is None:
    raise RuntimeError("SO-100 robot body is missing")
base.set("pos", "0 0 0")
worldbody.append(base)

for section_name in ("actuator", "contact"):
    section = robot.find(section_name)
    if section is None:
        raise RuntimeError(f"SO-100 model is missing its {section_name} section")
    scene.append(deepcopy(section))

fixed_jaw = base.find(".//body[@name='Fixed_Jaw']")
if fixed_jaw is None:
    raise RuntimeError("SO-100 Fixed_Jaw body is missing")
ET.SubElement(fixed_jaw, "camera", {
    "name": "wrist_cam", "pos": "0 -0.10 0.02",
    "xyaxes": "1 0 0 0 0.72 0.69", "fovy": "61",
})
scene.set("model", "so100_tabletop")
compiler = scene.find("compiler")
robot_compiler = robot.find("compiler")
if robot_compiler is None:
    raise RuntimeError("SO-100 model is missing compiler settings")
if compiler is None:
    compiler = ET.Element("compiler")
    scene.insert(0, compiler)
compiler.set("meshdir", "assets/")
compiler.set("angle", robot_compiler.get("angle", "degree"))
ET.indent(scene, space="  ")
OUTPUT_PATH.write_text(ET.tostring(scene, encoding="unicode") + "\n", encoding="utf-8")
print(f"wrote {OUTPUT_PATH.relative_to(ROOT)}")
