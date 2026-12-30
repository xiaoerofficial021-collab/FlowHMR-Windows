# FlowHMR Windows 桌面版

适用于 64 位 Windows 10 / 11，见 [最低配置与支持设备](../README.md#最低配置与支持设备)。基础包带 Python 3.10 和界面依赖，可以直接打开软件。生成前请选择并启用推理环境：NVIDIA 使用 CUDA，Windows 11 上的 AMD Radeon 使用 [ROCm](amd-rocm.md)，兼容的 Intel Arc 可试用 Intel XPU；Intel 和 AMD x64 处理器也可选实验性的纯 CPU 推理。

1. 下载 [FlowHMR-Windows.zip](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/releases/latest/download/FlowHMR-Windows.zip)，完整解压到一个有写入权限的目录。
2. 在解包后的 `FlowHMR` 文件夹里双击 `FlowHMR.exe`。程序使用独立窗口，不需要用浏览器。缺少 WebView2 或 VC++ 运行库时，程序会运行包里的微软安装程序。
3. 右上角 **运行环境** 会按设备推荐：RTX 50 系列使用 CUDA 12.8；RTX 20／30／40 系列使用 CUDA 12.1。GTX 10 系列可用 CUDA 12.1 试跑短片，实际表现取决于显存和驱动。已装的 12.6／12.9 仍可保留。AMD 用户按 [ROCm 说明](amd-rocm.md)配置。软件内下载支持续传，安装会校验文件及实际算子。运行环境分别存入 `runtime/environments`，启用时重启推理服务。
4. 点击右上角 **模型** → **下载全部公开模型**，或逐行选择要下载的模型。登录 [MANO 官网下载页](https://mano.is.tue.mpg.de/download.php) 取得 **Models & Code**（`mano_v1_2.zip`，男／女体型及 MANO）或 **Extended SMPL+H model**（`smplh.tar.xz`，中性体型）。基础动捕有其中一种官方体型即可。点 **导入模型压缩包…** 直接选择下载的文件，程序会自动解压、识别并显示结果；也可选择已解压的文件夹。详见 [模型目录说明](../models/README.md)。开始生成时才会加载推理模型。

Windows 便携包自带 FBX 导出组件。安装运行环境和模型后，可离线生成、预览和导出 FBX、VMD、VRMA 或 NPZ。程序设置、日志和任务历史留在解包目录。可双击 `check-install.cmd` 检查环境和模型。

CUDA 12.1 环境使用 PyTorch 2.5.1。由于这个版本的 [权重读取安全问题](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)，桌面版会校验 FlowHMR、SAM、VGGT、YOLOX 和 HaMeR 等公开推理权重的官方 SHA-256。

纯 CPU 推理在 **运行环境 → CPU** 安装（约 126 MB，模型另装）。固定机位与运动相机均能用 CPU 推理；没有原生 BF16 时 SAM 使用 FP32，耗时和内存占用会增加。HaMeR 手指精修目前需要 GPU，SAM 自带的手部估计仍会执行。建议先用短片试跑。

Windows 11 上的 Intel Arc A／B 系列和部分 Core Ultra Arc 核显可在 **运行环境 → Intel XPU** 试用。按 [Intel 的 PyTorch 驱动要求](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-12.html) 更新显卡驱动，下载完成后会检查本机 Intel GPU 上的算子。Intel GPU 负责 SAM 的图像编码；检测、相机估计、SAM 姿态解码、动作生成和导出由 CPU 完成。HaMeR 暂不支持此环境。普通 UHD 和旧 Iris Xe 不在这档的设备范围内。

便携版默认在启动时和运行期间每隔 12 小时检查 GitHub。打开右上角的 **检查更新** 面板，可以分别设置 **自动检查更新** 和 **发现新版本时弹窗提醒**。关闭自动检查后，仍可手动检查更新。只关闭弹窗时，顶栏仍会提示有新版本。

只想跳过当前版本的提醒，可勾选 **忽略 v… 的提醒**。再次打开面板可取消忽略或直接下载该版本。以后发布的版本仍按你的偏好提醒。设置在重启后保留。点击下载并通过校验后，程序会在下次启动时安装。模型、角色库、任务历史、设置和已安装的运行环境继续使用原来的目录。

打开 **检查更新** 面板，点 **手动更新** 可以直接选择已下载的官方 Windows ZIP，程序在后台校验和准备安装。**历史版本** 会列出 GitHub 发布的版本和本机缓存的上一个程序版本。本机缓存可离线切换。较早发布的 ZIP 可从列表下载并单独解压运行。

相机默认使用 **固定机位**。素材仅平移、推拉或缩放时通常可用此模式；镜头明显转向、俯仰或滚转时，选 **运动相机 · 自动**。独显优先保留正常分辨率和采样，显存不足时降低开销。AMD 核显推荐固定机位；选运动相机时，相机估计交给 CPU，自动最多采样 16 帧，系统内存不足时会尝试降低分辨率及采样密度。手动采样保留指定间隔，核显下过密时会提示加大间隔或改用自动。

普通人物检测只扫描所选起止帧，按区间内的实际人物轨迹生成动作；视频预览和多人对齐仍使用原素材帧号。重跑时改了起止帧，会重新检测新范围。单条轨迹超过 5000 帧时，任务面板会标出实验性长动作。

拍摄多人表演时，前排观众有时也会被检测到。启用 **人物交叉优化（实验性）** 后，点击 **框选开场范围**，预览会定位到原片开头，已选的起止帧不变。在画面中拖出矩形，尽量包含每位表演者的身体中心，避开观众。按 Esc 取消绘制，点击 **清除范围** 恢复全画面。

交叉优化从整段视频开头建立身份，再按选定帧段取用。选框按每条初始轨迹前 10 次实际检测的框中心中位数筛选，仍需 2–6 位初始人物。它只影响初始化，后续仍跟踪整幅画面，人物可以走出选框。初始化失败时仍会退回普通检测。重跑时改动或清除选框会重新选人，导入其他视频时选框会清空。

开启 **自动选择 SAM 批次** 后，软件会检查显存预算和系统内存余量，从一帧开始，根据实际峰值逐批调整。分配失败时会缩小批次，重试同一段素材。手动批次按指定帧数运行。

显存紧张时，自动模式可以把左右手分开处理。在分阶段加载的独立显卡上，如果整套 SAM 权重和单帧推理无法同时放入显存，软件会尝试把图像编码器的权重留在系统内存中，逐层送到 GPU 计算。这样会增加传输时间，保留原有的帧数和手部采样设置。单帧仍无法处理时，任务会提示需要释放哪种内存。

SAM 手部采样可选逐帧、每 2 帧或每 4 帧。建议在开启 HaMeR 手指精修时使用隔帧采样。

导出 FBX 时可选 **不添加 / T Pose / A Pose**。参考姿势写在 FBX 第 **−1** 帧，原动作帧号和多人的入场时刻保持不变。在 Blender 导入时将 **Animation Offset** 设为 `0`，可直接看到文件里的负帧号。

## 从源码运行

下面的命令在项目根目录执行。源码版需要 Python 3.10 x64 和支持 CUDA 12.8 的 NVIDIA 驱动。先初始化依赖的 Git 子模块：

```powershell
git submodule update --init third_party/YOLOX third_party/sam-3d-body third_party/vggt-omega
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt -c requirements-windows.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e ./third_party/YOLOX
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation ./third_party/KimodoMotionCorrection ./third_party/RGBMocapCorrection
.\.venv\Scripts\python.exe tools\windows\install_fbx.py
powershell -NoProfile -ExecutionPolicy Bypass -File tools\windows\build-exe.ps1
```

接触修正的源码构建需要 MSVC C++ 工具链，预编译的便携版已包含扩展。HaMeR 的推理代码和模型可在界面内下载。可先运行 `check-install.cmd`，再双击根目录的 `FlowHMR.exe`。

直接从源码运行纯 CPU 或低显存分阶段推理前，请用 `python tools/windows/adapt_sam.py` 让 SAM 依照推理设备加载；便携包在打包时已应用。若之后需要从这份源码打包，请从保持原始子模块内容的干净副本构建。

## 打包

在已验证的 Python 3.10 x64 / cu128 环境下，准备微软签名的 [WebView2 x64 离线安装程序](https://developer.microsoft.com/microsoft-edge/webview2/#download-section) 和 [Visual C++ x64 可再发行组件](https://aka.ms/vs/17/release/vc_redist.x64.exe)，使用下列名称保存：`MicrosoftEdgeWebView2RuntimeInstallerX64.exe`、`vc_redist.x64.exe`。还需要固定版本的 HaMeR 和 DINOv3 推理代码。打包只带代码和环境，不带模型权重。

将 `tools/windows/install_fbx.py` 指定的 `fbxsdkpy` wheel 放入同一先决条件目录，文件名保持为 `fbxsdkpy-2020.1.post2-cp310-none-win_amd64.whl`。打包会校验 SHA-256，并只提取运行所需的 `fbx.pyd`。

将 Microsoft 的 [.NET Runtime 10.0.15 x64 ZIP](https://builds.dotnet.microsoft.com/dotnet/Runtime/10.0.15/dotnet-runtime-10.0.15-win-x64.zip) 和 [Windows Desktop Runtime 10.0.15 x64 ZIP](https://builds.dotnet.microsoft.com/dotnet/WindowsDesktop/10.0.15/windowsdesktop-runtime-10.0.15-win-x64.zip) 也放入该目录，分别保存为 `dotnet-runtime-win-x64.zip` 和 `windowsdesktop-runtime-win-x64.zip`。便携包从 `runtime/dotnet` 加载桌面运行环境，打包时校验两个文件的 SHA-512。

```powershell
git clone https://github.com/facebookresearch/dinov3.git .cache\dinov3
git -C .cache\dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
curl.exe --fail --location https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/946fcce07b --output .cache\FFmpeg-9.0.2-Source.tar.gz
.\.venv\Scripts\python.exe -B tools\windows\package_release.py stage .cache\release-stage --prerequisites .cache\prerequisites --dinov3-source .cache\dinov3 --version X.Y.Z
.\.venv\Scripts\python.exe -B tools\windows\package_release.py pack .cache\release-stage dist\FlowHMR-Windows --ffmpeg-source .cache\FFmpeg-9.0.2-Source.tar.gz
```

暂存和输出目录必须尚不存在。打包会生成 `FlowHMR-Windows.zip`、校验文件、源码和相对当前 Git 提交的补丁。需要制作预装 cu128 的离线包时，可给 `stage` 加 `--bundle-cuda`；超出单附件大小的离线包才会分卷。

将 `X.Y.Z` 换成即将发布的版本号，发布标签使用 `windows-vX.Y.Z`。将生成的 `FlowHMR-Windows.zip` 和 `FlowHMR-Windows-Update.json` 一起作为发布附件上传，历史版本列表会据此显示应用内安装入口。下载校验使用 GitHub 提供的 SHA-256。首次从未含更新器的版本升级，以及启动器本身升级时，请完整解压发布包。
