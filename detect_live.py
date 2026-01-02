import cv2
import time
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def parse_arguments():
    parser = argparse.ArgumentParser(description='YOLOv8 Webcam Detection')
    parser.add_argument('--weights', type=str, default='runs/detect/train/weights/best.pt',
                        help='Path to YOLOv8 weights file')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--device', type=int, default=0, help='Webcam device ID (default: 0)')
    parser.add_argument('--width', type=int, default=640, help='Width of the frame')
    parser.add_argument('--height', type=int, default=480, help='Height of the frame')
    parser.add_argument('--fps', action='store_true', help='Display FPS counter')
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Load the YOLOv8 model
    print(f"Loading model from {args.weights}...")
    model = YOLO(args.weights)
    
    # Open webcam
    print(f"Opening webcam device {args.device}...")
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    
    print("Starting webcam detection. Press 'q' to quit.")
    
    # FPS counter variables
    prev_time = 0
    curr_time = 0
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image")
            break
            
        # Update FPS counter
        if args.fps:
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
            prev_time = curr_time
            
        # Run YOLOv8 inference
        results = model.predict(
            source=frame,
            conf=args.conf_thres,
            stream=True
        )
        
        # Process results
        for result in results:
            # Plot results on the frame
            annotated_frame = result.plot()
            
            # Display FPS if requested
            if args.fps:
                cv2.putText(
                    annotated_frame,
                    f"FPS: {fps:.1f}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
            
            # Display the annotated frame
            cv2.imshow("YOLOv8 Webcam Detection", annotated_frame)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()