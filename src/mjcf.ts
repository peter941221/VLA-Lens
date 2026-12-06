export const DEMO_MJCF = `<mujoco model="vla_lens_so101_fixture">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
  <default><joint damping="1" armature="0.02"/><geom friction="0.8 0.03 0.01"/></default>
  <worldbody>
    <body name="table" pos="0 0 -0.04"><geom name="table_top" type="box" size="0.48 0.38 0.04" rgba="0.22 0.25 0.24 1"/></body>
    <body name="red_cube" pos="0.17 0.09 0.025"><freejoint/><geom name="red_geom" type="box" size="0.025 0.025 0.025" rgba="0.88 0.25 0.18 1" mass="0.03"/></body>
    <body name="green_cube" pos="0.23 -0.03 0.025"><freejoint/><geom name="green_geom" type="box" size="0.025 0.025 0.025" rgba="0.28 0.73 0.43 1" mass="0.03"/></body>
    <body name="blue_cube" pos="0.10 -0.13 0.025"><freejoint/><geom name="blue_geom" type="box" size="0.025 0.025 0.025" rgba="0.27 0.48 0.82 1" mass="0.03"/></body>
    <body name="yellow_cube" pos="0.30 0.14 0.025"><freejoint/><geom name="yellow_geom" type="box" size="0.025 0.025 0.025" rgba="0.91 0.70 0.18 1" mass="0.03"/></body>
    <body name="arm_base" pos="-0.20 0 0.06">
      <geom name="base_geom" type="cylinder" size="0.07 0.06" rgba="0.18 0.20 0.20 1"/>
      <joint name="shoulder_pan" type="hinge" axis="0 0 1" range="-2 2"/>
      <body name="shoulder" pos="0 0 0.08"><geom type="box" size="0.055 0.055 0.08" rgba="0.35 0.62 0.60 1"/>
        <joint name="shoulder_lift" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
        <body name="upper_arm" pos="0 0 0.18"><geom type="box" size="0.045 0.045 0.18" rgba="0.35 0.62 0.60 1"/>
          <joint name="elbow_flex" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
          <body name="forearm" pos="0 0 0.30"><geom type="box" size="0.04 0.04 0.14" rgba="0.35 0.62 0.60 1"/>
            <joint name="wrist_flex" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
            <body name="wrist" pos="0 0 0.24"><geom type="box" size="0.035 0.035 0.10" rgba="0.35 0.62 0.60 1"/>
              <joint name="wrist_roll" type="hinge" axis="0 0 1" range="-3.1 3.1"/>
              <body name="gripper" pos="0 0 0.14"><geom type="box" size="0.04 0.04 0.06" rgba="0.28 0.42 0.42 1"/>
                <joint name="gripper" type="hinge" axis="0 1 0" range="-0.2 1.75"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <camera name="front" pos="0.70 0 0.50" quat="0.707 0 0.707 0" fovy="60"/>
    <camera name="wrist_cam" pos="-0.20 0 0.60" quat="0.707 0 0.707 0" fovy="61"/>
  </worldbody>
  <actuator>
    <position joint="shoulder_pan" kp="30" ctrlrange="-2 2"/>
    <position joint="shoulder_lift" kp="30" ctrlrange="-1.8 1.8"/>
    <position joint="elbow_flex" kp="30" ctrlrange="-1.8 1.8"/>
    <position joint="wrist_flex" kp="25" ctrlrange="-1.8 1.8"/>
    <position joint="wrist_roll" kp="20" ctrlrange="-3.1 3.1"/>
    <position joint="gripper" kp="15" ctrlrange="-0.2 1.75"/>
  </actuator>
</mujoco>`;
