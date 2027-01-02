"""Smoke test the distributed CPU landmark worker independently of the GPU job."""

from pathlib import Path
import hashlib, sys, subprocess, tempfile, zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "flowhmr/utils")]
from guide_runner import PACKAGE


def main():
    archive = HERE.parent.parent / "flowhmr/utils/detail_mp.zip"
    if not archive.is_file():
        raise ValueError("未找到手部组件，请运行 tools/detail_runtime/prepare.py --download。")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PACKAGE:
        raise ValueError("组件校验失败，请重新解压。")
    with tempfile.TemporaryDirectory(prefix="fhchk-") as folder:
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--test", folder]
        result = subprocess.run(cmd, cwd=folder, timeout=100)
        if result.returncode:
            raise RuntimeError("本机组件未通过，退出码 " + str(result.returncode))
        print("通过。手部关键点模型可以启动并处理图像。此项不检查显卡、HaMeR 或 PMX。")


def run_test(path):
    sys.path.insert(0, path)
    import numpy as np
    import cv2
    from mediapipe.python.solutions.hands import Hands
    from detail_guide import estimate
    from mediapipe.python.solutions.pose import Pose

    with Pose(model_complexity=1) as model:
        model.process(np.zeros((384, 512, 3), dtype="uint8"))
    print("正在用空白图像测试离线组件，首次加载可能需要几秒。")
    with (
        Hands(
            static_image_mode=True, model_complexity=1, max_num_hands=2, min_detection_confidence=0.32
        ) as a,
        Hands(
            static_image_mode=True, model_complexity=1, max_num_hands=2, min_detection_confidence=0.45
        ) as b,
    ):
        vals, q, _ = estimate(
            np.zeros((384, 512, 3), dtype="uint8"),
            np.array([[100, 100, 220, 220], [300, 100, 420, 220]], float),
            a,
            b,
        )
        if q.any() or np.isfinite(vals).any():
            raise ValueError("空帧检查异常")
        print("OpenCV", cv2.__version__, "NumPy", np.__version__)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--test":
        run_test(sys.argv[2])
    else:
        try:
            main()
        except Exception as exc:
            print(
                "未通过　"
                + str(exc)
                + "\n请检查 tools/detail_runtime/prepare.py --download 的结果和原版 Windows 运行环境，详见 README.md。"
            )
            sys.exit(1)
