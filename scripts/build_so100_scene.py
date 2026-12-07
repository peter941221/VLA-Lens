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
# Fitted from episode 0 contact states (even frames), validated on odd frames:
# median jaw residual 3.03 cm, P90 5.78 cm.
# Full episode 0 replay showed the original mount was 60 mm too low: the jaw
# entered the tabletop during the lift. The calibrated fixture mount is 60 mm
# higher and yields stable two-sided contact through the lift and transport.
base.set("pos", "-0.138 -0.094 0.054")
# Menagerie's native base faces away from the tabletop task. The SO-100
# follower profile rotates the assembly +90 degrees around Z to face the work
# area, which is also the orientation used by the demonstrations.
base.set("quat", "0.70710678 0 0 0.70710678")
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
    "xyaxes": "0.439397 -0.000009 -0.898293 -0.376505 0.907922 -0.184176", "fovy": "61",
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
