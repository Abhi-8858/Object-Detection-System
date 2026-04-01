import cv2
from detector import ObjectDetector

detector = ObjectDetector()

# 🔥 try 0, if not working change to 1
cap = cv2.VideoCapture(0)

print("Camera opened:", cap.isOpened())

prev_objects = set()

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Camera not working")
        break

    # detect
    results = detector.detect(frame)

    # collect detected objects
    current_objects = set()
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = detector.model.names[cls_id]
            current_objects.add(label)

    # 🔥 draw always (no freeze)
    frame = detector.draw_boxes(frame, results)

    # 🔥 print only when new object
    if current_objects != prev_objects:
        print("Detected:", current_objects)
        prev_objects = current_objects.copy()

    # 🔥 show screen
    cv2.imshow("Object Detection", frame)

    # 🔥 press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()