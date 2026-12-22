# 样题 001 · CAD 到三维模型（旧版混合展示 · 勿用于验收）

[打开单文件演示](../旧版混合展示_勿用于验收.html) · [本地视频](../preview/CAD2BIM_三维转换演示.mp4)

直接用支持 WebGL 2 的浏览器打开 HTML 即可。点击底部播放键，或选择三维模型、分层展开、CAD 平面。拖动时间轴查看中间步骤。点选构件可查看原始编号、IFC 类型、标高和外包尺寸。截图保存当前画布。

## 来源与范围

- 直接读取 [展示版模型](../../case_001/001.ifc) 的 611 个实体。通过 IfcOpenShell 按世界坐标提取三角面，保留模型米制坐标。显示时将原始 XYZ 映射到 Three.js 的 X、Z、负 Y，并对水平中心作统一平移。楼层展开按构件标识分组，屋面组包含顶板及闷顶梁。
- 平面图使用 P04 批次 `20261220-223314-912418` 的 001 建筑线稿及 P07 批次 `20261221-131153-721764` 的三层对齐矩阵。只保留局部平面线段，坐标取整到毫米。三维视图保留首层投影底图。
- 演示按构件类别重放生成顺序。分层偏移、门窗材质、屋面纹理只影响显示。保留原模型中的识别误差，不作为精度验收。没有读取参考 IFC，没有改动 P01–P22 生成流程。视频为独立录制的 28 秒无声演示，交互页的转换动画为 18 秒，可单独分层和环绕。
- [Three.js r180](https://github.com/mrdoob/three.js/tree/r180) 提供 WebGL 2 渲染与 OrbitControls，MIT 许可已嵌入 HTML。[esbuild 0.25.10](https://github.com/evanw/esbuild/tree/v0.25.10) 仅用于构建，采用 MIT 许可。与原有 WebGL 对比页分开，支持按构件标识拾取和逐阶段动画。

## 本地复现

在此目录执行以下命令。需本地已保留上述批次，构建环境需 Node.js、Python、NumPy、IfcOpenShell。页面验证及视频渲染还需 Python Playwright 和 Chrome，编码使用 FFmpeg。

```powershell
$env:THREE_BUILD=Join-Path $env:TEMP 'dev003-three-r180'
npm.cmd install --prefix "$env:THREE_BUILD" --no-fund --no-audit --ignore-scripts three@0.180.0 esbuild@0.25.10
python build.py
python check.py
python movie.py
```

若 FFmpeg 没有加入 PATH，可向 movie.py 传入可执行文件路径。构建和渲染重新写入同名展示文件，原模型与图纸始终只读。

## 本次自检

- 611 个实体编号唯一，坐标有限。首层、二层、三层分别保留 1651、1662、1377 段线。
- Chrome 断网模式验证三层切换、播放暂停、速度、时间轴、构件图层、点选编号、四个分层标注、截图导出和 390 像素窄屏。页面无外部请求。
- 视频逐帧解码核对为 840 帧、30 fps、1920 × 1080、H.264。
