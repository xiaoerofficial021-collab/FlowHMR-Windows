# FlowHMR Linux desktop shell

一个基于 Electron 的 Linux 桌面壳，复用本仓库现有的 **Web 前端**（`tools/web/`）和 **Python 后端**（`app.py`）。不重写业务逻辑，只替换 Windows 特有的 WebView2 / C# 启动器外壳。

## 架构

```
Electron 主进程 (TypeScript)
  ├─ BackendManager  — spawn app.py，等待 ready，进程组清理，崩溃重启
  ├─ Bridge (IPC)    — 复刻 window.pywebview.api，前端零改动
  └─ BrowserWindow   — 加载 http://127.0.0.1:<port>

Python 后端 app.py (Flask)  ← 现有代码，原样复用
  └─ Web UI tools/web/       ← 现有代码，原样复用
```

为什么可行：Windows 版本身就是 WebView2 套壳加载本地 Flask 页面。C# 启动器只做安装依赖、单实例、更新这几件事，全部有 Electron 等价能力。真正的动捕逻辑本来就是跨平台的。

## 前置条件

- Node.js 20+ 和 npm
- Python 3.10 环境，含项目依赖

**推荐用 venv**（不依赖 conda，更轻量）。在项目根目录（仓库根，不是 `tools/linux-electron/`）执行。

**方式 A：用 uv 装 Python 3.10 + 建 venv（最快，本机已验证）**

系统没有 `python3.10` 时不用 apt，uv 会直接下载独立 CPython，不碰系统：

```bash
cd /path/to/FlowHMR-Windows
uv python install 3.10
uv venv --python 3.10 .venv

# uv 建的 venv 默认无 pip，二选一：
uv pip install --python .venv/bin/python -U pip wheel setuptools   # 推荐，快
# 或： .venv/bin/python -m ensurepip --upgrade
```

**方式 B：系统已有 python3.10**

```bash
cd /path/to/FlowHMR-Windows
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
```

装好 venv 后安装依赖（两种方式通用）：

```bash
.venv/bin/python -m pip install -r requirements.txt -r tools/web/requirements.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e third_party/YOLOX
.venv/bin/python -m pip install --no-deps --no-build-isolation ./third_party/KimodoMotionCorrection ./third_party/RGBMocapCorrection
.venv/bin/python tools/windows/adapt_sam.py
```

也可以用 conda，两种方式等价：

```bash
conda create -n flowhmr python=3.10 -y && conda activate flowhmr
# 后续 pip 命令同上
```

模型权重与 SMPL-H 体型文件按 `docs/install.md` 下载到 `models/`。

**为什么推荐 3.10 而不是 3.14**：实测在 Python 3.14 下，`requirements.txt` 固定的 `torch==2.5.1+cu118` 没有 cp314 wheel（cu118 索引里 3.14 最低只有 torch 2.9），且 `numpy<2.0` 约束与 3.14 不兼容（numpy 1.x 没有 cp314 wheel，最早支持 3.14 的是 2.5.x）——pip 会陷入长时间依赖回溯。理论上换成 torch 2.9+cu128 + numpy 2.5 + scipy 1.18 可以装，但那已经偏离项目验证过的组合，模型算子兼容性未经验证。用 3.10 是最省事的路径。

**解释器自动探测顺序**（`BackendManager.resolvePython()`）：
1. `settings.json` 里显式配置的 `python`
2. 项目根 `.venv/bin/python`（标准 venv 位置，**推荐**）
3. `venv/bin/python`、`runtime/venv/bin/python`
4. 系统 `python3` / `python`

所以按上面的步骤在项目根建好 `.venv` 后，直接 `npm start` 就会自动用它，无需任何配置。若 venv 建在别处，在 `settings.json` 里填绝对路径即可：

```json
{ "python": "/home/user/envs/flowhmr/bin/python" }
```

## 开发运行

```bash
cd tools/linux-electron
npm install
npm start          # 编译 TS + 启动 Electron（自动启动 Python 后端）
```

**Sandbox 提示**：Linux 下 Electron 的 `chrome-sandbox` 需要 root:setuid 权限。源码版 `npm install` 后普通用户直接跑会报 `The SUID sandbox helper binary ... is not configured correctly`。已用两重方式处理：

1. `npm start` 脚本默认带 `--no-sandbox`（对本地单机应用安全）。
2. 本机也已用 `sudo chown root:root node_modules/electron/dist/chrome-sandbox && sudo chmod 4755 ...` 正确设置了 sandbox。若重装依赖后想去掉 `--no-sandbox`，重新执行这两条即可。

`npm start` 会自动探测项目根 `.venv/bin/python`、spawn `app.py`、等待 CUDA 设备就绪后加载界面。本机已验证：CUDA/NVIDIA 识别正常，界面显示真实模型状态（缺失 N/11）。

排错用 `npm run dev`，会打开 DevTools。若后端起不来，看 `~/.config/flowhmr-linux/logs/` 的后端日志。

**DINOv3 本地源码（可选）**：SAM 3D Body 用 `torch.hub.load("facebookresearch/dinov3")` 加载骨干，默认从 GitHub 下载。若要离线/加速，先运行一次本目录的补丁脚本：

```bash
.venv/bin/python tools/linux-electron/scripts/adapt_dinov3.py   # 幂等，可重复运行
```

它给 `third_party/sam-3d-body/.../backbones/dinov3.py` 加上 `FLOWHMR_DINOV3_LOCAL` 环境变量支持（未设置时仍走原 GitHub 路径）。把固定 commit (`6876159a`) 的 dinov3 源码解压到仓库根 `.cache/dinov3/`，Electron 启动后端时会自动探测并注入该变量。**不运行此脚本也不影响正常功能**，只是冷启动需联网下载 dinov3 源码。

**只想先看界面**（不装 torch/模型，接口用 mock 数据，界面完整可操作但不能生成动作）：

```bash
./preview-ui.sh          # 真实 Web UI + mock 后端，秒开
./preview-ui.sh real     # 等价于 npm start，用真 Python 后端
```

该脚本会自动清掉 WorkBuddy 宿主注入的 `ELECTRON_RUN_AS_NODE`，并启动一个轻量 UI 服务（`scripts/ui-server.js`）加载 `tools/web/` 的真实前端。

首次启动若后端起不来，检查 `~/.config/flowhmr-linux/logs/` 下的后端日志。若 Python 不在 PATH，在 `~/.config/flowhmr-linux/settings.json` 里设置 `python` 为解释器绝对路径。

## 设置

配置文件：`~/.config/flowhmr-linux/settings.json`

```json
{
  "python": "",
  "port": 0,
  "device": "auto",
  "extraArgs": [],
  "language": "",
  "maxRestarts": 3
}
```

- `python`：Python 解释器路径，留空则自动探测项目 `.venv` → 系统 `python3`/`python`
- `port`：后端端口，0 表示自动选空闲端口
- `device`：推理设备，`auto`/`cuda`/`cpu` 等
- `extraArgs`：额外传给 `app.py` 的参数，如 `["--vggt_interval", "10"]`
- `language`：记住的界面语言（前端 i18n 通过 bridge 读写）

## 打包

```bash
npm run dist             # AppImage + deb
npm run dist:appimage    # 仅 AppImage
npm run dist:deb         # 仅 deb
```

产物在 `dist-linux/`：`FlowHMR-0.1.0-x86_64.AppImage`（约 166 MB）和 `flowhmr_0.1.0_amd64.deb`（约 131 MB）。

国内网络下载 Electron/fpm 二进制慢时，用镜像脚本或设置 `ELECTRON_MIRROR=https://npmmirror.com/mirrors/electron/`：

```bash
npm run dist:appimage:cn
```

`extraResources` 会把整个项目源码（flowhmr/tools/assets/third_party 等）打到 `resources/flowhmr/`，但不含模型权重和 Python 环境——终端用户仍需按 `docs/install.md` 准备 conda 环境和模型。如需完全自包含的包，后续可把便携 Python 环境一并纳入 `extraResources`。

## 前端兼容性

`src/preload/index.ts` 注入的 `window.pywebview.api` 实现了现有前端用到的全部方法：

| 方法 | 用途 | 实现 |
|---|---|---|
| `get_ui_language` / `set_ui_language` | 语言偏好 | settings.json |
| `choose_model_folder` / `choose_model_archive` | 模型导入 | `dialog.showOpenDialog` |
| `choose_character_file` | 角色导入 | 选文件 + `POST /api/desktop/character-file` |
| `open_models_folder` / `open_runtime_folder` | 打开目录 | `shell.openPath` |
| `restart_runtime` | 重启后端 | BackendManager.restart() |
| `mcp_settings` / `mcp_activity` | MCP 桥接 | 本地 HTTP + 桌面会话密钥 |
| `check_updates` 等 | 更新 | 返回"由包管理器管理" |

preload 还会派发 `pywebviewready` 事件，前端据此同步语言/MCP/更新状态。

## 已知限制

1. **FBX 导出**：`fbxsdkpy` 只有 Windows wheel，Linux 下无法直接导出 FBX。NPZ/VMD/VRMA 不受影响；FBX 可走 Blender 路径绕过。
2. **HaMeR 手指精修 / Intel XPU / ROCm 自动探测**：这些 Windows 下由桌面壳配置的运行时，在 Linux 上需用系统 PyTorch 手动配置（见 `docs/install.md` 和 `docs/amd-rocm.md` 的 Linux 等价思路）。
3. **原生动作修正（Kimodo/RGBMocap）**：`tools/windows/install_correction.py` 是 Windows 安装器，Linux 下需从 `third_party/KimodoMotionCorrection` 源码用 CMake 编译（有 GCC 分支，x86_64 可用）。
4. **应用内更新**：Linux 版返回"由包管理器管理"，未接入 electron-updater。想启用可自行配置更新源。
5. **托盘图标**：当前用空图标占位，打包时 `resources/icon.png` 会生效。

## 测试

```bash
npm run build

# 1) 后端进程管理器单元测试（无需 GUI）
node scripts/test-backend.js

# 2) 外壳 / Bridge 冒烟测试（无需 Python/torch）
node scripts/mock-backend.js 18080 &
SHELL_TEST_URL=http://127.0.0.1:18080 DISPLAY=:0 \
  env -u ELECTRON_RUN_AS_NODE -u NODE_OPTIONS \
  ./node_modules/.bin/electron . --no-sandbox
# 结果写入 ~/.config/flowhmr-linux/shell-test-result.json
```

注意：在 WorkBuddy 等 Electron 宿主环境里调试时，需 `env -u ELECTRON_RUN_AS_NODE -u NODE_OPTIONS` 清除注入的环境变量，否则 electron 二进制会以纯 Node 模式运行。
