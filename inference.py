import cv2
import os
from ultralytics import YOLO
import easyocr
import numpy as np
from PIL import Image

class LicensePlateRecognizer:
    def __init__(self, model_path=None):
        if model_path is None:
            # Resolve the default model path relative to this script
            base_path = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_path, 'numberplate.pt')
            
        self.model = YOLO(model_path)
        self.reader = easyocr.Reader(['en'], gpu=False) # Set gpu=True if you have a GPU

    def preprocess_plate(self, plate_img):
        # Resize plate to improve OCR on small detections
        height, width = plate_img.shape[:2]
        plate_img = cv2.resize(plate_img, (width * 3, height * 3), interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Apply Bilateral Filter to remove noise while keeping edges sharp
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        
        return gray

    def recognize_text(self, plate_img):
        # First attempt with preprocessed image
        processed_plate = self.preprocess_plate(plate_img)
        results = self.reader.readtext(processed_plate)
        
        text = ""
        for (bbox, t, prob) in results:
            if prob > 0.3:
                text += t.upper() + " "
        
        # Fallback to original crop if no text detected
        if not text.strip():
            results = self.reader.readtext(plate_img)
            for (bbox, t, prob) in results:
                if prob > 0.3:
                    text += t.upper() + " "
        
        return text.strip()

    def detect_and_recognize(self, frame):
        results = self.model(frame)
        
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Crop the plate
                plate_crop = frame[y1:y2, x1:x2]
                
                if plate_crop.size == 0:
                    continue
                    
                # OCR the plate
                plate_text = self.recognize_text(plate_crop)
                
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'conf': conf,
                    'text': plate_text
                })
                
                # Draw bounding box and text
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return frame, detections

if __name__ == "__main__":
    # Test on a dummy image or handle error if no image provided
    recognizer = LicensePlateRecognizer()
    print("Recognizer initialized.")
