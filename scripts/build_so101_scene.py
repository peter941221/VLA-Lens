from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco


ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "public" / "assets" / "so101"
SCENE_PATH = ASSET_ROOT / "so101_tabletop.xml"
ROBOT_PATH = ASSET_ROOT / "robotstudio_so101" / "so101.xml"
OUTPUT_PATH = ASSET_ROOT / "assembled_scene.xml"


scene = mujoco.MjSpec.from_file(str(SCENE_PATH))
robot = mujoco.MjSpec.from_file(str(ROBOT_PATH))

for material in robot.materials:
    if not material.name.startswith("sts3215"):
        material.rgba = [0.30, 0.62, 0.68, 1.0]

if "<option" not in SCENE_PATH.read_text(encoding="utf-8"):
    for name in dir(robot.option):
        if not name.startswith("_"):
            setattr(scene.option, name, getattr(robot.option, name))

mount = scene.site("so101_mount")
if mount is None:
    raise RuntimeError("The pinned tabletop scene no longer contains so101_mount")

scene.attach(robot, site=mount, prefix="")
model = scene.compile()
xml_root = ET.fromstring(scene.to_xml())
defaults = xml_root.find("default")
if defaults is None:
    raise RuntimeError("Compiled scene is missing its default settings")

for wrapper in list(defaults):
    if wrapper.tag == "default" and "class" not in wrapper.attrib:
        index = list(defaults).index(wrapper)
        for child in list(wrapper):
            wrapper.remove(child)
            defaults.insert(index, child)
            index += 1
        defaults.remove(wrapper)

compiler = xml_root.find("compiler")
if compiler is None:
    compiler = ET.SubElement(xml_root, "compiler")
compiler.set("meshdir", "robotstudio_so101/assets")
ET.indent(xml_root, space="  ")
OUTPUT_PATH.write_text(ET.tostring(xml_root, encoding="unicode") + "\n", encoding="utf-8")
check = mujoco.MjModel.from_xml_path(str(OUTPUT_PATH))

required = [
    (mujoco.mjtObj.mjOBJ_BODY, "red_cube"),
    (mujoco.mjtObj.mjOBJ_BODY, "green_cube"),
    (mujoco.mjtObj.mjOBJ_BODY, "blue_cube"),
    (mujoco.mjtObj.mjOBJ_BODY, "yellow_cube"),
    (mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan"),
    (mujoco.mjtObj.mjOBJ_JOINT, "shoulder_lift"),
    (mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex"),
    (mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex"),
    (mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll"),
    (mujoco.mjtObj.mjOBJ_JOINT, "gripper"),
    (mujoco.mjtObj.mjOBJ_CAMERA, "front"),
    (mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"),
]
for kind, name in required:
    if mujoco.mj_name2id(check, kind, name) < 0:
        raise RuntimeError(f"Compiled scene is missing {name}")

print(f"MuJoCo {mujoco.__version__}: {OUTPUT_PATH.relative_to(ROOT)}")
print(f"bodies={check.nbody} geoms={check.ngeom} joints={check.njnt} cameras={check.ncam}")
