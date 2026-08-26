# WebGPU PCB Interactive Placer — MVP

这是一个**可直接在浏览器运行**的交互式 PCB placement 原型。目标不是替代 KiCad，而是验证：在 2k–10k footprint 规模下，能否把 placement 的高频内循环放进 WebGPU，做到工程师拖动元件时持续局部重排。

布局计算完全在浏览器的 WebGPU 中运行。所有物理层在同一批 dispatch 中更新；网络 HPWL 可以跨层，实体重叠只在同层产生排斥力，不需要后台计算服务。

## Hybrid Optimization MVP

页面内置面向 `N ≤ 250` 的 Hybrid 验证路径：

```text
continuous refinement → legalization → parallel SA → refinement
```

浏览器版本的 SA 已在 WebGPU compute shader 中执行。每条 chain 由独立 GPU invocation 维护状态，translate / swap / rotate proposal、旋转矩形碰撞、板框采样、pin-aware Manhattan wirelength、Metropolis acceptance 和 RNG 都留在 GPU buffer 中；JavaScript 只按批次调度并低频读取 chain 状态。Legalizer 与连续精修目前仍使用 JavaScript，最终布局直接写回主 WebGPU placer buffer 渲染与分析。

默认启动 `2,048` 条独立 chain，每条 chain 使用一个 64-lane workgroup（共 131,072 个 shader invocation）；UI 可提高到 `4,096`。workgroup 内并行检查碰撞，HPWL 使用器件 incident-link 表做增量更新，热循环没有设备级全局原子计数。整个 SA dispatch 结束后才回读 score/acceptance，并仅将 GPU score 最好的 16 个候选布局拷回 CPU 做严格 Legalizer 复核。实际 chain 数会根据设备的 storage-buffer 和 dispatch 限制自动裁剪。

勾选侧栏的 **持续运行 Hybrid** 后，优化器会从上一轮最佳合法布局继续执行下一轮，直到取消勾选。每轮只在结果不劣于输入布局时写回，因此持续运行不会因为高温 SA 接受较差 proposal 而回退。手动拖动、修改固定约束、重置或切换设计会自动停止该循环。

命令行 benchmark 没有浏览器 WebGPU device，因此保留同算法的 CPU fallback，用于确定性回归和 CPU/GPU 质量对照。

侧栏的 `Repo 34 / 67 / 87` 会直接载入仓库中的三块真实 KiCad 测试板。命令行回归和基准：

```bash
npm test
npm run benchmark:hybrid
```

真实 PCB 可能包含有意伸出 `Edge.Cuts` 的板边连接器。Hybrid 导入时会将这类器件保留为固定 terminal，不把已有机械外伸误判为可修复的布局错误。

## 当前实现

- 直接读取本地 `.kicad_pcb`
  - 新 KiCad `(footprint ...)`
  - 老 KiCad `(module ...)`
- 解析：
  - footprint 位置 / 旋转 / F.Cu/B.Cu / locked
  - pad 局部坐标、尺寸、net
  - Edge.Cuts 的实际多边形板框（含圆弧细分、孔洞和多轮廓）
- 直接读取本地 ODB++ `.tgz` / `.tar.gz` / `.tar`
  - 浏览器内完成 gzip + TAR 解包，不需要上传或后端转换
  - 解析 step profile 实际多边形、顶/底 component layer、元件 pin 与 net
- WebGPU 全 GPU-resident placement state
- **pin-center HPWL**
  - 每个 net 的 `minX/maxX/minY/maxY` 由 WGSL `atomicMin/atomicMax` 生成
  - placement force 使用 HPWL extreme-pin 的近似 subgradient
- **GPU uniform-grid broad phase**
  - footprint center 写入 GPU grid bucket
  - 每个 footprint 只扫描空间邻域 bucket
  - narrow phase 使用旋转后 AABB overlap
- GPU 多边形 board boundary penalty（奇偶填充规则支持孔洞和多轮廓）
- WebGPU instanced rendering：
  - footprint
  - pad
  - ratsnest
- 交互：
  - 左键拖 footprint
  - Shift+左键 / 中键平移
  - 滚轮缩放
  - `F` 固定/解锁器件
  - `Space` 暂停/继续
- 实时统计：HPWL / overlap pair / grid overflow / FPS / GPU iteration rate
- 内置压力案例：
  - 2k footprint / 8k pad / 4k net
  - 5k footprint / 20k pad / 10k net
  - 10k footprint / 40k pad / 20k net
- 导出 placement JSON

## 运行

WebGPU + ES module 不建议直接双击 `index.html`。在项目目录启动本地 HTTP server：

```bash
python -m http.server 8000
```

然后 Chrome / Edge 打开：

```text
http://localhost:8000
```

建议：

- Chrome / Edge 新版本
- Windows + NVIDIA 驱动开启硬件加速
- 浏览器设置中确认 WebGPU 可用

ODB++ 文件可直接选择 `.tgz`、`.tar.gz` 或未压缩的 `.tar` job archive。导入器会选择包含 `eda/data` 的 step，并从该 step 的 `profile` 和 component layers 建立与 KiCad 导入相同的 placement 数据模型。

页面右上角会显示 `WebGPU ✓`。如果 WGSL 编译或设备创建失败，错误会直接显示在画布上。

## 先怎么压你的 24 GB GPU

1. 默认 2k case，`GPU iterations / frame = 8`。
2. 看 `Render FPS` 和 `GPU iter/s`。
3. 依次点 5k / 10k。
4. 如果仍明显 >5 FPS，把 iterations/frame 提到 16、24、40。
5. `Grid bucket overflow` 应尽量保持 0；如果上升，减小/增大 grid cell 要结合元件密度调。

注意：24 GB VRAM 对这个数据规模绰绰有余，主要瓶颈预计是每帧邻域碰撞访问和 HPWL/force dispatch，而不是容量。

## 真实大板 benchmark

### 1. PowerPC Open Hardware Notebook Motherboard（推荐）

项目：

```text
https://gitlab.com/power-progress-community/oshw-powerpc-notebook/powerpc-laptop-mobo
```

这是实际开源笔记本主板。KiCad 官方大型 test-board 页面记录其导入版本约为：

- 8,235 pads
- 4,644 vias
- 53,920 tracks
- 1,743 nets

仓库包含 `KiCAD/` 版本。

下载后，在页面点 **打开 .kicad_pcb**，从仓库里选择对应 PCB 文件即可。也可以运行本项目的下载脚本，它会列出找到的所有 `.kicad_pcb` 文件。

### 2. CIAA-ACC（GitHub，下载更方便）

```text
https://github.com/ciaa/Hardware/tree/master/PCB/ACC/CIAA_ACC
```

确认的 PCB 文件路径：

```text
PCB/ACC/CIAA_ACC/ciaa_acc.kicad_pcb
```

文件约 6.3 MB。KiCad test-board 页面记录它约有 3,161 pads、59k tracks、787 nets（不同历史统计版本的 via 数略有变化）。

## Windows 下载 benchmark

PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download-benchmarks.ps1
```

下载完成后脚本会打印 `.kicad_pcb` 文件路径。

## 当前明确没有做

第一版刻意把边界限制得很清楚：

- **不做自动布线**
- 不读取/优化现有 tracks、vias
- 不跑 KiCad DRC
- 不做 differential pair / impedance / SI / PI
- overlap 当前用 footprint 图形/pad 推导出的矩形 envelope，并做 rotated-AABB；还不是 courtyard polygon SAT
- B.Cu footprint 的镜像处理是简化近似
- 不直接回写 `.kicad_pcb`，只导出 JSON
- 不直接回写 ODB++ archive；ODB++ package 外形目前由元件 pin envelope 近似
- HPWL bbox 是精确 pin-center bbox；**优化梯度是近似 subgradient**，不是完整 smooth analytical placer

这些限制是故意的：第一阶段先回答最关键的问题——**2k–10k footprint 的 placement inner loop 能不能在你的 GPU 上稳定达到 ≥5 FPS。**

## 下一步

如果真实 laptop board 跑下来有余量，下一版优先加：

1. F.CrtYd/B.CrtYd polygon collision
2. footprint group / connector-edge / keepout constraints
3. active-net / active-component 局部优化，而不是每帧全板更新
4. coarse routing-congestion grid
5. 松手后的更深 refinement
6. 写回 KiCad placement
