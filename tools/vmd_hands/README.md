# 离线复核和修补 VMD 手势

在浏览器本地打开 [hand_editor.html](hand_editor.html)，选择角色动作 VMD。先查看对应区间，选中手、手指和指节后调整，再另存副本。页面不依赖服务器或模型。请在原角色上复查手指接触，尤其是大拇指、手掌和道具附近。

以下示例均在 FlowHMR 项目根目录执行。便携版可用 runtime\python.exe，开发环境可换成正在使用的 python。

## 检查动作

```powershell
.\runtime\python.exe -I -B -X utf8 tools\vmd_hands\check_motion.py motion.vmd motion.npz
```

支持单个或多个文件。在源文件旁另存检查报告，已有同名文件会保留。角度和速度阈值用于定位值得检查的区间。角色骨轴、相机、蒙皮及真实快速动作都会影响判断，标记不代表必然需要修正。

## 可选的原片复核

需要手部精修模块和 CPU 关键点组件。先按 tools/detail_runtime 中的说明准备 detail_mp.zip。这一步仅适合由同一单人片段直接导出的 FlowHMR VMD 2。不要使用变速、重新剪辑或多人片段。

```powershell
.\runtime\python.exe -I -B -X utf8 tools\vmd_hands\refit.py source.mp4 motion.vmd
```

根据关节开合趋势估计时间偏移，限定可调整的指骨和速度。证据不足时停止。原始 VMD、音视频和未选中的轨道保持不变。建议导入 Blender 或 MMD 对照副本。

## 测试

```powershell
python -m unittest discover -s tools/vmd_hands
node tools/vmd_hands/hand_editor.cjs
```

视频复核用例使用合成关节数据，缺少对应精修模块时会跳过该组。浏览器脚本测试使用 Node.js 内置库。
