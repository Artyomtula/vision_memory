import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .demo import make_demo
from .detector import LABELS, Detector
from .memory import find
from .video import analyze


def main():
    parser = argparse.ArgumentParser(description="Vision Memory — поиск предметов на видео")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("video", type=Path, nargs="?", help="путь к локальному видео")
    action.add_argument("--demo", action="store_true", help="проверить на деморолике")
    action.add_argument("--find", choices=sorted(LABELS), help="найти последний кадр")
    parser.add_argument("--id", type=int, help="конкретный номер объекта для --find")
    parser.add_argument("--run", type=Path, help="папка результатов")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--stride", type=int, default=1, help="обрабатывать каждый N-й кадр")
    parser.add_argument("--size", type=int, default=640, help="размер входа YOLO")
    parser.add_argument("--conf", type=float, default=0.25, help="порог уверенности")
    parser.add_argument(
        "--show", action="store_true", help="показывать кадры во время обработки"
    )
    args = parser.parse_args()
    if args.find and not args.run:
        parser.error("Укажи папку анализа через --run.")
    if args.id is not None and not args.find:
        parser.error("--id используется вместе с --find.")
    if args.stride < 1:
        parser.error("Шаг должен быть не меньше 1.")
    if args.size <= 0 or not 0 < args.conf <= 1:
        parser.error("Размер должен быть положительным, порог уверенности от 0 до 1.")
    if args.video and not args.video.is_file():
        parser.error(f"Нет файла {args.video}")
    try:
        if args.find:
            find(args.run, args.find, args.id)
            return
        folder = args.run or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
        if folder.exists():
            parser.error(f"Папка {folder} занята. Укажи новую папку через --run.")
        detector = Detector(args.device, args.size, args.conf)
        print(f"YOLO26n • {detector.device} • {args.size} px")
        if args.demo:
            with TemporaryDirectory() as temp:
                analyze(make_demo(Path(temp)), folder, detector, args.show, args.stride)
            find(folder, "cup")
        else:
            analyze(args.video, folder, detector, args.show, args.stride)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
