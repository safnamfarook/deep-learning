from ultralytics import YOLO

model = YOLO("yolo11m-seg.pt")

model.train(data = "custom_dataset.yaml", imgsz = 650, device = "mps",
	batch = 8, epochs = 100, workers = 3)
