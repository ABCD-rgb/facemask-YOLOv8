import os
import cv2
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def parse_arguments():
    parser = argparse.ArgumentParser(description='YOLOv8 Inference on Images and Videos')
    parser.add_argument('--source', type=str, required=True, help='Path to image or video file')
    parser.add_argument('--weights', type=str, default='runs/detect/train2/weights/best.pt',
                        help='Path to YOLOv8 weights file')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--save-dir', type=str, default='output', help='Directory to save results')
    parser.add_argument('--view', action='store_true', help='Display results in real-time')
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load the YOLOv8 model
    print(f"Loading model from {args.weights}...")
    model = YOLO(args.weights)
    
    # Check if input is an image or video
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: {args.source} does not exist")
        return
    
    print(f"Running inference on {args.source}...")
    
    # Run inference
    results = model.predict(
        source=args.source,
        conf=args.conf_thres,
        save=True,
        project=args.save_dir,
        name='inference'
    )
    
    # Display results if requested
    if args.view:
        is_video = source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']
        
        if is_video:
            # For video, we need to manually display frames
            cap = cv2.VideoCapture(args.source)
            if not cap.isOpened():
                print("Error opening video file")
                return
            
            result_video_path = Path(args.save_dir) / 'inference' / source_path.name
            if not result_video_path.exists():
                print(f"Processed video not found at {result_video_path}")
                return
                
            cap = cv2.VideoCapture(str(result_video_path))
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                cv2.imshow('YOLOv8 Inference', frame)
                
                # Press Q to exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
        else:
            # For images, just display the result
            result_img_path = list(Path(args.save_dir).glob('inference/*.jpg'))[0]
            if result_img_path.exists():
                img = cv2.imread(str(result_img_path))
                cv2.imshow('YOLOv8 Inference', img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
    
    print(f"Results saved to {Path(args.save_dir) / 'inference'}")

if __name__ == "__main__":
    main()