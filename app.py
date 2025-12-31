import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from inference import LicensePlateRecognizer

st.set_page_config(page_title="License Plate Recognition", layout="wide")

st.title("🚗 License Plate Recognition System")
st.markdown("Upload an image or video to detect and recognize license plates.")

@st.cache_resource
def load_recognizer():
    return LicensePlateRecognizer()

try:
    recognizer = load_recognizer()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

tab1, tab2 = st.tabs(["📸 Image Recognition", "🎥 Video Recognition"])

with tab1:
    uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        img_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        with st.spinner("Processing image..."):
            processed_img, detections = recognizer.detect_and_recognize(img_bgr)
            
        # Convert BGR back to RGB for Streamlit
        processed_img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with col2:
            st.image(processed_img_rgb, caption="Processed Image", use_container_width=True)
            
        if detections:
            st.subheader("Detected License Plates")
            for i, det in enumerate(detections):
                st.write(f"**Plate {i+1}:** {det['text']} (Confidence: {det['conf']:.2f})")
        else:
            st.warning("No license plates detected.")

with tab2:
    uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Process Video"):
            cap = cv2.VideoCapture(video_path)
            st_frame = st.empty()
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            all_detections = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every 5th frame for speed (optional, can be adjusted)
                if frame_count % 5 == 0:
                    processed_frame, detections = recognizer.detect_and_recognize(frame)
                    
                    # Store unique detections
                    for det in detections:
                        if det['text'] not in [d['text'] for d in all_detections]:
                            all_detections.append(det)
                    
                    # Convert BGR to RGB for Streamlit
                    frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    st_frame.image(frame_rgb, channels="RGB", use_container_width=True)
                
                frame_count += 1
                progress = frame_count / total_frames
                progress_bar.progress(progress)
                status_text.text(f"Processing frame {frame_count}/{total_frames}...")

            cap.release()
            status_text.text("Processing complete!")
            
            if all_detections:
                st.subheader("Summary of Detected License Plates")
                # Sort by confidence or text uniqueness
                for i, det in enumerate(all_detections):
                    st.write(f"**Plate {i+1}:** {det['text']} (Confidence: {det['conf']:.2f})")
            else:
                st.warning("No license plates detected in the video.")
