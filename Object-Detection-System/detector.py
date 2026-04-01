from ultralytics import YOLO
import cv2

class ObjectDetector:

    def __init__(self):
        # better model (accurate)
        self.model = YOLO("yolov8m.pt")

    def detect(self, frame):
        return self.model(frame, conf=0.25)

    def draw_boxes(self, frame, results):
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]

                # draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # label
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)

        return frame