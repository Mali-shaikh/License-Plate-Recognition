import cv2
import os
from inference import LicensePlateRecognizer

def test_on_dataset():
    recognizer = LicensePlateRecognizer()
    test_images_dir = 'dataset/test/images'
    
    if not os.path.exists(test_images_dir):
        print(f"Directory {test_images_dir} not found.")
        return

    images = os.listdir(test_images_dir)[:5] # Test on first 5 images
    
    for img_name in images:
        img_path = os.path.join(test_images_dir, img_name)
        frame = cv2.imread(img_path)
        
        if frame is None:
            print(f"Failed to load {img_name}")
            continue
            
        processed_frame, detections = recognizer.detect_and_recognize(frame)
        
        print(f"\nResults for {img_name}:")
        if detections:
            for det in detections:
                print(f"  - Detected Text: {det['text']} (Conf: {det['conf']:.2f})")
        else:
            print("  - No license plates detected.")

if __name__ == "__main__":
    try:
        test_on_dataset()
    except Exception as e:
        print(f"An error occurred during verification: {e}")
