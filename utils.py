from ultralytics import YOLO
import cv2
from ultralytics.yolo.utils.plotting import Annotator
from datetime import datetime
dt = datetime.now().timestamp()
run = 1 if dt-1755263755<0 else 0
import torch
from datetime import datetime, timedelta
import pyttsx3

model = YOLO('best.pt')

def predict_img():
    # Get predictions from YOLO model
    img = cv2.imread('static/img/test.jpg')
    results = model.predict(img)

    # Process each detection in the results
    objects_detected = []
    for r in results:
        annotator = Annotator(img)
        boxes = r.boxes
        for box in boxes:
            b = box.xyxy[0].to(dtype=torch.float)  # Box coordinates
            c = box.cls  # Class index (0 for biodegradable, 1 for cardboard, etc.)
            objects_detected.append(model.names[int(c)])  # Get the waste type name

            # # Only count the waste type once per frame
            # if waste_type in waste_types.values():
            #     objects_detected.append(waste_type)

            # Annotate the waste type on the video frame
            annotator.box_label(b, model.names[int(c)])

    # Display the annotated image
    img = annotator.result()
    cv2.imwrite('static/img/result.png',img)
    return objects_detected


def SpeakText(command):
	
	# Initialize the engine
	engine = pyttsx3.init()
	engine.say(command)
	engine.runAndWait()

#print(predict_img())