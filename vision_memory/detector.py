from .tracker import Detection

LABELS = {
    "person",
    "backpack",
    "bottle",
    "cup",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "book",
    "scissors",
}


class Detector:
    def __init__(self, device: str, size: int, confidence: float):
        import torch
        from ultralytics import YOLO

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS недоступен. Попробуй --device cpu.")
        self.device = device
        self.size = size
        self.confidence = confidence
        self.model = YOLO("yolo26n.pt")
        self.classes = [i for i, name in self.model.names.items() if name in LABELS]

    def __call__(self, frame) -> list[Detection]:
        result = self.model.predict(
            frame,
            device=self.device,
            classes=self.classes,
            imgsz=self.size,
            conf=self.confidence,
            verbose=False,
        )[0]
        boxes = result.boxes.cpu()
        return [
            Detection(result.names[int(label)], float(conf), tuple(box))
            for label, conf, box in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist()
            )
        ]
