import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import loadMujoco from "@mujoco/mujoco";

const root = resolve("public/assets/so100");
const xml = readFileSync(join(root, "assembled_scene.xml"), "utf8");
const mujoco = await loadMujoco({
  locateFile: (file) => file.endsWith(".wasm") ? resolve("node_modules/@mujoco/mujoco/mujoco.wasm") : file,
});
const vfs = new mujoco.MjVFS();

function addFiles(directory) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const filename = join(directory, entry.name);
    if (entry.isDirectory()) addFiles(filename);
    else vfs.addBuffer(relative(root, filename).replaceAll("\\", "/"), readFileSync(filename));
  }
}

addFiles(root);
let compiledModel;
let expertModel;
let data;
try {
  compiledModel = mujoco.MjModel.from_xml_string(xml, vfs);
  assert.equal(compiledModel.nu, 6, "SO-100 must expose six position actuators");
  for (const name of ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]) {
    assert.ok(mujoco.mj_name2id(compiledModel, mujoco.mjtObj.mjOBJ_JOINT.value, name) >= 0, `missing joint ${name}`);
    assert.ok(mujoco.mj_name2id(compiledModel, mujoco.mjtObj.mjOBJ_ACTUATOR.value, name) >= 0, `missing actuator ${name}`);
  }
  const expectedRanges = [[-1.92, 1.92], [-3.32, 0.174], [-0.174, 3.14], [-1.66, 1.66], [-2.79, 2.79], [-0.174, 1.75]];
  for (let index = 0; index < expectedRanges.length; index += 1) {
    for (let bound = 0; bound < 2; bound += 1) {
      assert.ok(Math.abs(compiledModel.actuator_ctrlrange[index * 2 + bound] - expectedRanges[index][bound]) < 0.001, `actuator ${index} range must retain Menagerie radians`);
    }
  }
  for (const name of ["red_cube", "green_cube", "blue_cube", "yellow_cube", "box", "Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"]) {
    assert.ok(mujoco.mj_name2id(compiledModel, mujoco.mjtObj.mjOBJ_BODY.value, name) >= 0, `missing body ${name}`);
  }
  for (const name of ["top", "wrist_cam"]) {
    assert.ok(mujoco.mj_name2id(compiledModel, mujoco.mjtObj.mjOBJ_CAMERA.value, name) >= 0, `missing camera ${name}`);
  }

  data = new mujoco.MjData(compiledModel);
  const jointNames = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"];
  const targets = [0.2, -1.05, 1.05, 0.61, 0, 0.4];
  data.ctrl.set(targets);
  for (let step = 0; step < 500; step += 1) mujoco.mj_step(compiledModel, data);
  const positions = jointNames.map((name) => Number(data.qpos[compiledModel.jnt_qposadr[compiledModel.jnt(name).id]]));
  assert.ok(positions.every(Number.isFinite), "joint state must remain finite while tracking controls");
  let moved = 0;
  for (let index = 0; index < targets.length; index += 1) {
    if (targets[index] !== 0 && Math.abs(positions[index]) > 0.005) moved += 1;
  }
  assert.ok(moved >= 4, "at least four SO-100 actuators must respond to nonzero controls");
  assert.ok(Array.from(data.cam_xpos).every(Number.isFinite), "camera poses must remain finite");
  expertModel = mujoco.MjModel.from_xml_string(readFileSync(join(root, "whitebox_expert_scene.xml"), "utf8"), vfs);
  for (const field of ["mesh_vert", "mesh_face", "geom_dataid", "geom_bodyid", "geom_type", "geom_size"]) {
    assert.deepEqual(Array.from(expertModel[field]), Array.from(compiledModel[field]), `expert replay ${field} must match browser geometry`);
  }
  assert.equal(expertModel.actuator_gainprm[5 * 10], 5000, "recorded expert fixture must retain the historical Jaw gain");
  console.log(`MuJoCo WASM ${compiledModel.nbody} bodies, ${compiledModel.njnt} joints, ${compiledModel.ncam} cameras, ${compiledModel.nu} actuators; tested joint response from zero state.`);
} finally {
  data?.delete();
  expertModel?.delete();
  compiledModel?.delete();
  vfs.delete();
}
