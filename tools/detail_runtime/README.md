# 可选的 CPU 关键点组件

手部、视线、眼睑和表情工作进程共用这个准备工具。默认不联网。只有运行准备命令时才会在本机生成组件，仓库中不包含模型或轮子。

在 Windows x64 版 FlowHMR 根目录执行下列命令。使用随程序提供的 CPython 3.10，先关闭正在处理任务的服务。

```powershell
.\runtime\python.exe -I -B -X utf8 tools\detail_runtime\prepare.py --download
.\runtime\python.exe -I -B -X utf8 tools\detail_runtime\check_engine.py
```

第一次下载约 52.6 MiB。离线环境可以从 [prepare.py](prepare.py) 的 DOWNLOADS 清单获取两个指定版本的 wheel 和一份 face_landmarker.task，保留文件名放入同一目录，再运行以下命令。

```powershell
.\runtime\python.exe -I -B -X utf8 tools\detail_runtime\prepare.py --from-dir D:\packages
```

- 从 PyPI 获取 [MediaPipe 0.10.21](https://pypi.org/project/mediapipe/0.10.21/) 和 [protobuf 4.25.6](https://pypi.org/project/protobuf/4.25.6/)。从 Google 获取 [Face Landmarker float16 v1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)。使用前请核对适用的模型和组件许可。
- [构建清单](recipe.json) 仅选择工作进程需要的条目。两个初始化文件限定默认导入范围。原生绑定与模型数据保持不变。详见 [第三方说明](MediaPipe-NOTICE.txt)、[MediaPipe](mediapipe-0.10.21.txt)、[OpenCV](OpenCV-3.4.10.txt) 和 [protobuf](protobuf-4.25.6.txt) 许可。
- 验证输入长度、SHA-256、清单和每份输出的 SHA-256。已存在的组件校验通过后复用，遇到同名不同内容会停止。可以保留已成功构建的部分，排查失败原因后再次执行。
- 输出仅为 flowhmr/utils 下的 detail_mp.zip、iris29.zip 和 face30.zip。程序运行时在临时目录解包，子进程结束后清理。不向 Python 环境安装依赖。
- check_engine.py 使用空白图验证手部与姿态 CPU 推理。它不评估真人识别质量。可在项目根目录执行 python -m unittest discover -s tools/detail_runtime -p test_prepare.py 检查构建逻辑。
