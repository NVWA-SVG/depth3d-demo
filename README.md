# 图片转裸眼 3D Demo（Depth-Anything-V2-Base + 本机 GPU 真 3D 场景）

纯前端 + 可选本机 RTX GPU 后端的「单图转裸眼 3D」网页与安卓应用 Demo：
- **前端内置 `Depth-Anything-V2-Base`**：完全在浏览器 / 安卓本地离线运行，结合联合双边滤波、背景遮挡扩散补全、28 步光线步进视差、电影级景深虚化、动态微光与「破框出屏 3D 画框」。
- **本机 RTX GPU 真 3D 场景后端（`server/gpu_server.py`）**：调用本机 CUDA 显卡运行 `Depth-Anything-V2-Large` + `Big-LaMa` AI 背景补全，生成双层真 3D 场景，支持 **「真 3D 网格」** 与 **「3D 高斯点云」** 两种渲染风格及大角度自由旋转缩放。

## 一键启动（Windows）

- 双击项目根目录下的 [启动3D Demo.bat](file:///d:/AI/depth3d-demo/启动3D%20Demo.bat)（或 `d:\AI\01-Launchers\Image\Depth3D-Demo.bat`），会自动拉起本机 GPU 真 3D 后端（若检测到 `d:\AI\ComfyUI\.venv\Scripts\python.exe`）并启动前端页面 `http://localhost:5173`。
- 也可单独双击 [启动GPU真3D后端.bat](file:///d:/AI/depth3d-demo/启动GPU真3D后端.bat) 启动 `http://127.0.0.1:7865` GPU 推理服务。

## 命令行运行

```bash
cd d:\AI\depth3d-demo
npm install
npm run dev
```

构建生产包：

```bash
npm run build
```

## 工作原理

1. **前端 2.5D 模式（`src/depth.js` + `src/renderer.js`）**
   - 使用 `@huggingface/transformers` 在浏览器端加载内置的 `onnx-community/depth-anything-v2-base`（优先 `WebGPU fp16`，不支持时回退 `WASM q8`）。
   - 采用百分位对比度拉伸与**联合双边滤波（Joint Bilateral Filter）**保持物体轮廓锐利，并通过 **遮挡背景扩散补全（Disocclusion Inpaint）** 消除侧视时的前景边缘拉丝。
   - WebGL2 片元着色器执行离轴透视投影、28 步光线步进 + 6 步二分细化、12 点 Vogel 景深散景、法线微光与破框出屏画框。
2. **本机 GPU 真 3D 模式（`server/gpu_server.py` + `src/scene3d.js`）**
   - 后端在 CUDA 上运行 `depth-anything/Depth-Anything-V2-Large-hf` 生成超清深度图，对陡峭深度边缘的前景遮挡区执行 `Big-LaMa`（`big-lama.pt`）AI 补全，并用距离场平滑外推背景深度。
   - 前端 `True3DRenderer` 使用硬件 `DEPTH_TEST` 渲染「切割陡崖的前景网格 + AI 补全背景网格」（支持切换为「3D 高斯点云」），支持拖拽 ±35° 水平 / ±22° 俯仰旋转与滚轮缩放。
3. **交互与导出（`src/main.js`）**
   - **自动动画**、**鼠标 / 触控**、**陀螺仪**（HTTPS 页面可用）。
   - **全屏沉浸体验**：点击 `⛶ 全屏`、双击画布或按 `F` 键进入全屏，按 `Esc` 退出。
   - **导出**：支持导出 PNG 深度图、AI 补全背景图及 `WebM` 动画视频。

## 参考开源项目

- [`joshuatz/depth-viewport`](https://github.com/joshuatz/depth-viewport)
- [`dougalder/DeepParallax`](https://github.com/dougalder/DeepParallax)
- [`huggingface/transformers.js-examples`](https://github.com/huggingface/transformers.js-examples)
