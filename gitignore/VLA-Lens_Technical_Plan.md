# VLA-Lens 技术设计与开发计划

VLA-Lens 是在浏览器中检查视觉语言动作策略（Vision-Language-Action Policy，VLA）的机器人仿真工具。这类策略依据相机图像、任务指令和机器人状态生成动作。首个公开交付是 SO-101 桌面任务回放。读者可拖动时间轴，查看同一采样时刻的前置和腕部相机、机器人和物体位姿、可用的空间分析信号，以及模型当时预测的姿态。

当前实现已落地 Vite + TypeScript、单线程 MuJoCo Web Worker、Three.js 视口、上游 SO-101 场景资产、动作单位转换、相机快照和 JSON 导出。浏览器启动验收仍需在目标 Chrome/Edge 环境完成。项目许可证为 Apache-2.0，第三方依赖和上游资产保留原许可证。

建设顺序为 001 仿真和录制、002 静态回放、003 本地策略闭环、004 背景对照实验。四周是每阶段约一周的排期假设。版本候选、性能目标和误差阈值将在对应阶段实测。静态回放采用预生成资源。实时控制在本地浏览器与 Windows Subsystem for Linux 2（WSL2，Windows 上运行 Linux 环境的方式）之间运行。轻量模型的纯浏览器推理、第二款机械臂和复杂软体物理属于后续扩展。

## 一、系统结构

```text
[SO-101 source + Python reference] --> [Scene assets + fixture]
                                          |
                                          v
[Pointer input] ------------------> [MuJoCo worker]
                                          |      ^
                                 snapshot |      | targets
                                          v      |
                                    [Three.js]   |
                                          |      |
                                          v      |
                                      [Capture] ---> [Local policy bridge]
                                          |
                                          v
                                  [Recorded episode] ---> [Static replay]
```

物理计算在 Web Worker（浏览器独立执行线程）里运行单线程 MuJoCo WebAssembly（WASM，可在浏览器执行的编译产物）。主线程负责 Three.js 绘制、相机采集和界面交互。Worker 以带场景代号和步号的快照输出位姿，复制到可移交内存（Transferable ArrayBuffer，交给接收线程后发送端退出持有）。离屏图像采集使用同一份快照。可用帧取最新完整值，录制器明确记录缺帧和采样频率。单线程构建可用普通静态服务器提供，避免将依赖跨源隔离的多线程配置引入首版。[MuJoCo 4.1.0 浏览器绑定](https://github.com/google-deepmind/mujoco/blob/4.1.0/wasm/README.md) · [MDN 可移交内存](https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects)

前端以 Vite 和 TypeScript 构建。Vite 把应用、Worker 和相关资源整理成可静态分发的文件，TypeScript 在构建时检查字段类型。渲染候选是 Three.js `0.186.0` 的 `WebGPURenderer`。自定义材质使用 Three.js Shading Language（TSL，以节点表达颜色和深度计算），渲染基线分别验证 WebGPU 与同一渲染器的 WebGL2 回退。物理候选是 `@mujoco/mujoco@4.1.0`。阶段 001 通过启动、加载和静态构建测试后，提交记录依赖确切版本的锁定文件。[Vite 构建](https://vite.dev/guide/build.html#public-base-path) · [Three.js r186 后端选择](https://github.com/mrdoob/three.js/blob/r186/src/renderers/webgpu/WebGPURenderer.js#L50) · [MuJoCo 4.1.0 npm 发布包](https://registry.npmjs.org/@mujoco%2fmujoco/4.1.0)

## 二、SO-101 场景和物理

### 资产与装配

上游场景固定为 Hugging Face `lerobot/so101-tabletop-mujoco` 修订 `e68145d8bd793c27fa2c13e31369a616895c5acb`，其中包含 Menagerie 的 `robotstudio_so101`。MuJoCo XML（MJCF）描述机器人、桌面、关节和接触参数。下面的上游代码确定了装配位置和名称规则，浏览器资产继承这两个条件即可按原名称查找关节和相机。

```python
    if spec.site(MOUNT_SITE) is not None:
        spec.attach(arm, site=MOUNT_SITE, prefix="")
    else:
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
    return spec.compile()
```

在 WSL2 使用上游固定的 Python MuJoCo `3.3.7` 复用装配过程，保留 `so101_mount`、材质配置和机械臂物理选项。导出已装配 MJCF、原始 STL 网格和纹理，记录源修订、生成步骤、文件哈希、修改和许可。模型卡及机械臂许可标注 Apache-2.0，分发前逐项核对桌面纹理和其他资源的来源。浏览器侧采用 `MjVFS`（Virtual File System，向引擎提供内存中的文件目录）与带资产参数的 XML 加载入口。发布包的类型声明已确认这些入口存在，组装文件、纹理路径与浏览器实际加载由阶段 001 验证。[上游装配源码](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L88) · [Python 依赖](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/requirements.txt) · [资产许可](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/robotstudio_so101/LICENSE) · [浏览器包及类型声明来源](https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-4.1.0.tgz)

### 时钟、状态与交互

固定步长（Fixed Timestep）是一次物理计算前进的仿真时长。浏览器基线设为 2 ms，即 500 步每秒。Worker 使用单调时钟（Monotonic Clock，系统时间被调节时仍按经过时间计数）累积时间预算，每满 2 ms 执行一步并保留余数。渲染按显示刷新读取最新快照。正常前台的 10 s 应走 5,000 步。隐藏页面时暂停，恢复时重新锚定。前台过载时限制追赶并记录丢弃时间。仿真时间由整数步号乘步长计算。[MuJoCo 仿真循环](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)

上游机械臂 XML 步长为 5 ms，Python 环境按默认 30 Hz 重新分配每个动作周期的物理步数，取 7 步，每步约 4.762 ms。浏览器 2 ms 和上游这套参数各自记录，跨环境验证资产、动作单位和相机几何。同一引擎、初始状态和输入序列才用来验证轨迹复现，并记录容差。[机械臂 MJCF](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/robotstudio_so101/so101.xml) · [上游重设步长](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L140)

物理步结束后检查派生位姿与当前状态同一时刻。几何体和相机的刷新可验证 `mj_kinematics` 后接 `mj_camlight`，这两个函数分别计算物体世界姿态和相机位置朝向。重置恢复固定初始状态、控制目标和物体姿态，清空外力、待处理输入、相机回读和策略队列，再计算第 0 步的快照。场景代号递增，晚到的旧结果失效。[MuJoCo API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html) · [上游重置](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L217)

交互使用鼠标射线（Ray Casting，从屏幕指针向场景发射一条虚拟线）挑选方块，以限幅弹簧阻尼（Spring-Damper，按距离施力，并按速度减轻振荡）在物理步内施加外力。固定拖拽速度及路径验证方块接触桌面与其他方块。松手、取消、重置都清零外力。

## 三、坐标、相机与空间投影

### 世界坐标和图像采集

MuJoCo 的世界坐标以 Z 轴朝上，Three.js 场景以 Y 轴朝上。坐标在物理与渲染的交界处统一变换。`(x, y, z)` 对应 `(x, z, -y)`，即绕 X 轴旋转 -90°。例如 MuJoCo 向上 1 m 映射成 Three.js 向上 1 m。朝向用同一基变换，四元数（Quaternion，用四个数表达三维转动）从 MuJoCo 的 `w,x,y,z` 转入 Three.js 的 `x,y,z,w`。加载网格时明确其局部坐标是否转轴。原始网格保留 MuJoCo 局部轴时，世界旋转作用在左侧。网格局部轴也已转换时，对旋转同时应用反向局部基变换。鼠标世界目标走逆变换。用不对称位置和旋转样本校验位置、方向及轴向，渲染几何体使用实际世界位姿并保留相对刚体的偏移。[MuJoCo 坐标与表示](https://mujoco.readthedocs.io/en/stable/modeling.html#coordinate-frames) · [Three.js Quaternion](https://threejs.org/docs/#api/en/math/Quaternion)

主视口可独立绕场景浏览。观测键 `front` 和 `wrist` 分别对应 MJCF 的 `front` 和 `wrist_cam`。基准画幅为 640 x 480，固定资产的垂直视场角（Vertical Field of View，画面上下覆盖的角度）分别为 60° 和 61°。腕部相机每次采样使用当前位姿。用相机内参（Intrinsics，决定空间方向落到哪个像素的投影参数）、外参（Extrinsics，相机相对世界的位置和朝向）以及画幅做校准。比较初始姿态和至少一个腕关节转动姿态，覆盖画面中央与边缘。阶段 001 的建议容差为参考点误差不超过 2 px。[环境相机配置](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L289) · [前相机 MJCF](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/so101_tabletop.xml#L95) · [腕相机 MJCF](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/robotstudio_so101/so101.xml#L204)

采集时冻结观测快照，分别渲染双相机图像，再异步把像素从显卡读回。读回期间保留相应缓冲区，画面返回后按观测号归档。输出统一为左上角原点、行向下。用四角不同颜色的图案，在 WebGPU 和 WebGL2 分别验证方向、通道顺序、每行占用字节数和写入录像后的结果。r186 的 WebGPU 分支直接返回带 GPU 行跨度的映射内存，遇到行填充按已验证的尺寸和格式重新打包。模型前处理在原始画幅上应用，并逐相机保存裁剪、缩放、补边以及图块坐标到原图的映射。[r186 WebGPU 像素读回源码](https://github.com/mrdoob/three.js/blob/r186/src/renderers/webgpu/utils/WebGPUTextureUtils.js#L803) · [r186 WebGL2 像素读回源码](https://github.com/mrdoob/three.js/blob/r186/src/renderers/webgl-fallback/utils/WebGLTextureUtils.js#L1239)

### 热图的空间对齐与解释

热图（Heatmap）为每个像素区域赋值，可表示注意力权重或人为标定信号。使用冻结的观测快照渲染相机深度预通道（Depth Pre-Pass，先记录每个像素最近实心表面的位置）。将主视口中待着色的表面点投影到这台相机，检查相机前方、近远裁剪面、图像边界与已裁图区域。将待着色点和最近表面的深度统一为相机朝前方向上的米制距离。若待着色点更远，且差距超过容差，就屏蔽该点。先用前后两块标定板验证遮挡，再按实测设置毫米级容差。首版每次选择一个相机信号，保留投影和二维图的并排验证方式。[Three.js 深度纹理](https://threejs.org/docs/#api/en/textures/DepthTexture) · [Three.js TSL](https://github.com/mrdoob/three.js/wiki/Three.js-Shading-Language)

每张热图保存信号类型、来源、归一化方法和可用的模型层或预测步。合成角标或方块标定信号标为 Synthetic。真实注意力（Attention，模型内部对输入表示分配的权重）只有在具体权重和推理路径已验证时展示。若需切换注意力实现才能导出权重，单独检查该路径对动作结果和耗时的影响。高权重是调试线索，扰动前后变化也需结合实验控制条件解读。[PyTorch 缩放点积注意力](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 四、录制与回放数据契约

录制以一次运行（Episode，从初始状态到结束）为单位。版本化清单（Manifest，列出文件及解释方式的索引）保存格式版本、场景和引擎版本、模型配置、初始状态或种子、坐标和单位、相机参数及资源校验值。首版采用 JSON 索引加独立图像文件，深度二进制和其他载荷声明形状、数值类型、字节顺序和无效值。每条观测由 `episode_id + obs_id` 唯一标识，以整数 `physics_step` 为时间轴依据。所提字段是首版设计，阶段 001 以写出样本并回读为确认点。[JSON 标准 RFC 8259](https://www.rfc-editor.org/rfc/rfc8259)

```text
+-------------+------------------------------------------------------+
| Record      | Content                                              |
+-------------+------------------------------------------------------+
| Episode     | Schema, assets, runtime, units, step, initial state  |
| Observation | ID, physics step, poses, front and wrist references  |
| Camera      | Image, size, pose, projection, origin, transforms    |
| Signal      | Observation ID, camera key, values, provenance       |
| Prediction  | Observation ID, action layout, stride, raw targets   |
| Applied     | Actual tick, source prediction, target, status       |
+-------------+------------------------------------------------------+
```

同一观测的机器人、方块和双相机共享步号。深度、热图、动作预测和执行结果均有明确的观测引用，有数据时写入。无独立深度文件的回放可用录制的场景几何与相机参数重建深度。拖动时间轴只展示所选观测及其关联记录，缺少的信号显示为缺失。可用两次录制观察扰动前后的差异，比较时依据明确的共同初始状态和扰动步号。读入文件时检查版本、资源路径、预期长度、相机键名、步号顺序和引用完整性，遇到部分下载错误仍可报告具体缺帧。回放直接渲染录制的场景位姿，因此可重复查看接触后的现场。

## 五、本地策略闭环

### 动作含义与预测姿态

动作块（Action Chunk）是模型对未来多个控制时刻给出的一批目标。SO-101 上游顺序为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。前五项是以度为单位的绝对关节目标。夹爪以 0–100 表示，由执行器上下限线性映射，0 对应下限，100 对应上限，50 对应中点。MuJoCo 运行时铰链关节使用弧度。统一适配函数处理索引、角度、夹爪和限幅，并供预测展示与实际仿真使用。[上游动作顺序](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L52) · [上游转换源码](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L255)

预测姿态以半透明机械臂显示。它使用正向运动学（Forward Kinematics，已知关节角即可计算每段连杆位置），在独立状态上写入目标关节姿态并计算几何体。它可呈现关节目标预计的几何位置。方块接触、抓取结果和实际轨迹来自执行记录。对于末端位姿形式的模型，先完成逆运动学（Inverse Kinematics，从期望末端位姿求对应关节角）适配及参考测试。存在模型动作时间聚合时，公开的预测姿态和执行记录也写明使用的动作序列。[MuJoCo 正向计算](https://mujoco.readthedocs.io/en/stable/programming/simulation.html) · [LeRobot ACT 配置](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)

### 控制时钟和乱序处理

控制节拍（Control Tick）表示允许切换目标的离散时刻，以整数编号表示。推荐每秒 30 个控制节拍。对于每秒推进 500 步的浏览器，编号为 `k` 的节拍在 `ceil(k * 50 / 3)` 个物理步完成后、下一步积分前调度。从 `k = 0` 起，边界依次为物理步 0、17、34、50，间隔 17、17、16 步。这样每三个节拍刚好跨 50 步。

采集记录明确的 `first_action_tick`，它是动作块第 0 项在训练和适配约定中预定应用的控制节拍。首版适配后的块约定每项覆盖一个控制节拍，声明动作步幅为 1。收到结果后，Worker 在实际首次可接管的 `apply_tick` 计算下面的索引。公式使用同一仿真时钟的节拍编号，真实经过的时间单独用于性能报告。

```text
start_index = apply_tick - first_action_tick

Example: first_action_tick = 0, result arrives at 60 ms of simulation time.
The next available boundary is tick 2, physics step 34 (68 ms).
Apply index 2 if the chunk has at least three entries.
```

索引为负时缓存到起始节拍，超出动作块时判为过期。响应只有在当前节拍提交目标前进入 Worker 才能参与该节拍调度。测试响应恰在边界前、边界后和动作块末尾到达。生效的目标在两次控制更新之间零阶保持（Zero-Order Hold，即维持上个目标）。冷启动使用初始化目标，断流维持最后有效目标并记录次数和时长。拖拽实验记录扰动时刻和第一次应用新预测的实际时刻。[SO-101 30 Hz 环境](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L57)

### 本地传输和策略选择

本地服务提供浏览器页面和 WebSocket（浏览器与 Python 持续双向通信的连接），部署设计以本机回环地址为边界。页面和接口使用同一来源，服务校验 Origin（发起页面的来源）、消息大小及格式。公开静态回放由静态资源驱动。WSL2 到宿主浏览器的回环访问在目标机器进行验证。[WSL 网络说明](https://learn.microsoft.com/en-us/windows/wsl/networking) · [WebSocket Origin 与消息验证](https://cheatsheetseries.owasp.org/cheatsheets/WebSocket_Security_Cheat_Sheet.html)

上行使用 `session_id`、`request_id`、`obs_id`、`physics_step`、相机键名、规范化前的关节状态、指令和图像。下行回传相同标识，附动作布局、单位、`first_action_tick`、长度、动作步幅和可选热图。首版约定一个请求在途，优先采用 JSON 和 Base64 图像（Base64 用文本表示图像字节）。请求超时释放在途位置，之后只接受当前请求及会话的响应。场景重置、取消或重连使旧会话失效。格式或维度不符的结果作为错误记录。只有测出图像编码或传输占用显著时才比较二进制帧。[JSON 标准 RFC 8259](https://www.rfc-editor.org/rfc/rfc8259) · [Base64 标准 RFC 4648](https://www.rfc-editor.org/rfc/rfc4648#section-4)

先用确定性响应桩（Deterministic Stub，按测试输入按时返回预设动作）验收时序，再选与场景、相机和关节数据匹配的 ACT（Action Chunking with Transformers，预测多步动作的控制策略）或 SmolVLA（支持语言任务输入的视觉语言动作模型）。记录权重修订、训练或适配数据、相机键、图像前处理、动作尺度、任务和控制频率。语言切换实验使用已核对支持文本的模型。[LeRobot ACT](https://huggingface.co/docs/lerobot/act) · [LeRobot SmolVLA](https://huggingface.co/docs/lerobot/smolvla)

## 六、实验方法和性能记录

性能报告分别给出渲染帧间隔、有效前台物理步速、不可用时间，以及采集到新动作第一次应用的端到端延迟。端到端耗时用同一个时钟域的采集和应用时间，跨进程阶段以各进程独立测得的持续时间辅助定位。帧间隔和动作延迟报告中位数与第 95 百分位（p95，约 95% 样本处于该值以内），并报告样本数、丢帧或断流、浏览器版本、硬件、图像尺寸、渲染后端及场景。60 FPS 和 80 ms 分别是待测的渲染和延迟目标，阶段交付表使用可直接观察的功能条件。

扰动实验先固定目标方块、任务、初始状态集合、最大时长、扰动方向和触发步。建议 20 组初始状态，每组运行一次无扰动和一次横向推开 10 cm 的试验，实际位移与触发时刻随录制保存。成功条件建议采用目标方块进入盒内并保持到约定步数，盒内几何判定参考上游。在相同版本记录两组成功次数、成对差异、超时和时延。运行 GPU 实验前及运行中检查其他计算任务干扰。[上游盒内判断](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L269)

背景对照在干净场景模型通过预先设定的成功门槛后执行。3D Gaussian Splatting（3DGS，使用许多带透明度的三维斑点描绘扫描场景）只作为视觉背景。使用有明确重分发许可的资产，标定桌面高度、尺度与前景遮挡，保证两路策略相机真实看到背景变化，前景接触参数、初始状态和权重保持一致。r186 的 `GaussianSplat` 明确支持同一 WebGPU 渲染器的 `forceWebGL` 回退。源码按后端走不同的颜色与排序路径，应分别记录背景是否正确可见和性能。先测试一份资产再做成对试验，记录两组成功次数、成对差异、延迟以及版本组合。[Three.js r186 发布记录](https://github.com/mrdoob/three.js/releases/tag/r186) · [GaussianSplat r186 源码](https://github.com/mrdoob/three.js/blob/r186/examples/jsm/objects/GaussianSplat.js#L78)

## 七、开发顺序与验收

```text
[001 Interactive SO-101 and recording]
                   |
                   v
[002 Verified replay] ---> [First public release]
                   |
                   v
[003 Local control and perturbation]
                   |
                   v
[004 Paired background experiment]
```

### 001 · 仿真与录制，约五个工作日

1. 第 1 天建立最小构建，导出装配资产。验收浏览器可加载六个具名关节、两台相机、桌面和四个方块，且 Python 参考与浏览器都能读到对应对象。固定依赖、资产来源和复现步骤。

2. 第 2 天完成 Worker、时钟、快照和重置。使用注入时钟测试 30、60、120、144 Hz 和轻微随机抖动下，前台 10 s 精确推进 5,000 步。另测隐藏恢复、过载限额、连续重置和旧快照失效。

3. 第 3 天完成主视口和双相机诊断。两路 640 x 480 图像通过角标和已知空间点验证方向与位置。前视和腕视各检查初始姿态及腕部转动姿态。WebGPU 和强制 WebGL2 的加载及读回分别留记录。

4. 第 4 天完成方块拖拽、碰撞、取消外力和固定脚本录制。记录初始状态、步号、位姿和双摄图像，导出夹爪两端、中点、关节角与越界限幅参考样本。逐条回读并检查两路图像和场景位姿指向同一观测。

5. 第 5 天从干净检出构建，在 Chrome 与 Edge 的目标环境从站点根路径、项目子路径加载。记录空闲、拖拽和采集期间的帧间隔与步速，交付静态构建、资产生成说明、测试记录和一段样本。阶段 002 使用该样本继续验收。

### 002 · 可验证回放，约一周

交付静态打开的时间轴、双相机画面、线性深度遮挡热图和半透明预测姿态。先用合成角标和运动参考动作覆盖完整链路，再导入有可核对来源的模型记录。验收包括前后遮挡板、背向及视野外点、热图行方向、预处理裁剪边界、预测姿态与上游动作转换、缺帧处理和随机跳转后的同观测对齐。公开演示注明每段录制的数据来源和分析信号。发布前验证静态路径及资源许可。

### 003 · 本地闭环与扰动，约一周起

用固定响应验证控制边界、延迟、耗尽、断流、重置、超时后新请求和乱序。随后接入匹配权重，完成干净场景和配对扰动实验，输出原始采样、成功判定和性能记录。模型适配耗时由干净场景结果决定。干净场景基线和验收门槛在背景实验前固定。

### 004 · 背景对照，约一周起

选择一份背景资产，在两台策略相机完成尺度、遮挡和画幅验收。按照同起点两次运行分别测干净和杂乱背景，交付实验配置、原始记录、成对结果和复现说明。性能或效果受渲染后端影响时按实测记录。阶段交付允许根据有效基线与资产来源推后。
