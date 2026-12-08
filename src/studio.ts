import * as THREE from "three";

export const STUDIO_LAYER = 1;
export const POLICY_WORLD_LAYER = 2;

export function addStudio(scene: THREE.Scene): void {
  const studio = new THREE.Group();
  scene.add(studio);

  const worktop = new THREE.MeshStandardMaterial({ color: "#36464c", roughness: 0.79 });
  const metal = new THREE.MeshStandardMaterial({ color: "#27353b", roughness: 0.52, metalness: 0.35 });
  const floor = new THREE.MeshStandardMaterial({ color: "#1d282e", roughness: 1 });
  const marker = new THREE.MeshBasicMaterial({ color: "#91b5b4" });

  function box(size: [number, number, number], position: [number, number, number], material: THREE.Material) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
    mesh.position.set(...position);
    mesh.receiveShadow = true;
    studio.add(mesh);
    return mesh;
  }

  const top = box([0.8, 0.03, 0.8], [0.2, -0.015, 0], worktop);
  top.castShadow = true;
  box([0.8, 0.055, 0.8], [0.2, -0.0575, 0], metal).castShadow = true;
  for (const x of [-0.16, 0.56]) {
    for (const z of [-0.36, 0.36]) {
      box([0.043, 0.66, 0.043], [x, -0.415, z], metal).castShadow = true;
    }
  }
  // The calibrated base footprint ends 54 mm above the worktop.
  box([0.104, 0.008, 0.128], [-0.111, 0.004, 0.094], metal).castShadow = true;
  box([0.096, 0.046, 0.118], [-0.111, 0.031, 0.094], metal).castShadow = true;
  box([14, 0.06, 14], [0, -0.775, 0], floor);
  box([14, 5, 0.04], [0, 1.75, -1.65], floor);
  box([0.04, 5, 14], [-1.25, 1.75, 0], floor);

  const gridPoints: number[] = [];
  for (let index = 0; index <= 14; index += 1) {
    const offset = index * 0.05;
    gridPoints.push(-0.15 + offset, 0.0004, -0.35, -0.15 + offset, 0.0004, 0.35);
    gridPoints.push(-0.15, 0.0004, -0.35 + offset, 0.55, 0.0004, -0.35 + offset);
    box([0.0016, 0.0003, index % 2 === 0 ? 0.018 : 0.009], [-0.15 + offset, 0.0005, 0.372], marker);
  }
  const grid = new THREE.BufferGeometry();
  grid.setAttribute("position", new THREE.Float32BufferAttribute(gridPoints, 3));
  studio.add(new THREE.LineSegments(grid, new THREE.LineBasicMaterial({ color: "#4b6469" })));

  const key = new THREE.DirectionalLight("#f4faff", 2.4);
  key.position.set(0.35, 1.5, 0.75);
  key.target.position.set(0.11, 0, 0);
  Object.assign(key.shadow.camera, { left: -0.72, right: 0.72, top: 0.72, bottom: -0.72, near: 0.1, far: 3 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.normalBias = 0.001;
  key.castShadow = true;
  studio.add(key, key.target);

  const rim = new THREE.DirectionalLight("#9bd9dd", 0.9);
  rim.position.set(-0.55, 0.8, -0.7);
  studio.add(rim, new THREE.HemisphereLight("#d3e2e8", "#3b4c53", 0.85));
  studio.traverse((object) => object.layers.set(STUDIO_LAYER));
}
