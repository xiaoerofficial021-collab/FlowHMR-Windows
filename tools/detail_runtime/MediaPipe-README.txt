FlowHMR Detail 的手部关键点离线运行组件

此目录供 Windows x64 版 CPython 3.10 独立子进程加载。模型按原路径读取，必须先完整解压。
保留 MediaPipe Hands 和 Pose 的 CPU 完整模型，model_complexity 固定使用 1。
复用 FlowHMR 自带的 NumPy 1.26.4，不替换系统 Python 或原有 cv2。不要向此目录安装其他包。
请保留原版 Windows VC++ 运行库和媒体组件。若出现原生库或模型加载失败，可用较短的英文路径重新解压。
更多来源、授权及改动见 NOTICE.txt 与 licenses 目录。
