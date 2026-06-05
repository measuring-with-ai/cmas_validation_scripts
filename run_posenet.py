import cv2
import tensorflow as tf
import tensorflow_hub as hub
import json
import argparse
import os
import numpy as np

# Exact COCO keypoint order matching your PoseNet JSON format
COCO_KEYPOINTS = [
    "nose", "leftEye", "rightEye", "leftEar", "rightEar",
    "leftShoulder", "rightShoulder", "leftElbow", "rightElbow",
    "leftWrist", "rightWrist", "leftHip", "rightHip",
    "leftKnee", "rightKnee", "leftAnkle", "rightAnkle"
]

def run_posenet_to_json(input_video_path, output_json_path):
    print("Loading MoveNet (PoseNet successor) model from TF Hub...")
    # Using MoveNet Thunder for high accuracy
    model = hub.load("https://tfhub.dev/google/movenet/singlepose/thunder/4")
    movenet = model.signatures['serving_default']

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video_path}")
        return

    all_frames_data = []
    frame_idx = 1  # 1-based index matching "frame_0001.png"

    print(f"Processing video: {input_video_path}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        
        # MoveNet Thunder expects a 256x256 RGB image
        input_image = cv2.resize(frame, (256, 256))
        input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        input_image = tf.expand_dims(input_image, axis=0)
        input_image = tf.cast(input_image, dtype=tf.int32)

        # Run inference
        outputs = movenet(input_image)
        # Output shape is [1, 1, 17, 3] -> [batch, person, keypoint, [y, x, score]]
        keypoints_data = outputs['output_0'].numpy()[0, 0, :, :]

        frame_filename = f"frame_{frame_idx:04d}.png"
        
        # Track data for this frame
        keypoints_list = []
        total_score = 0.0

        for idx, part_name in enumerate(COCO_KEYPOINTS):
            y_norm, x_norm, score = keypoints_data[idx]
            
            # Convert back to native float types for JSON serialization
            score = float(score)
            total_score += score
            
            keypoints_list.append({
                "score": score,
                "part": part_name,
                "position": {
                    "x": float(x_norm * w),  # Convert normalized X to pixels
                    "y": float(y_norm * h)   # Convert normalized Y to pixels
                }
            })

        # Calculate the overall frame pose score
        avg_score = total_score / len(COCO_KEYPOINTS)

        frame_data = {
            "frame": frame_filename,
            "pose": {
                "score": avg_score,
                "keypoints": keypoints_list
            }
        }

        all_frames_data.append(frame_data)
        frame_idx += 1

    cap.release()

    # Ensure target folder structures exist
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    # Save results to JSON with clean alignment indentation
    with open(output_json_path, 'w') as f:
        json.dump(all_frames_data, f, indent=2)
        
    print(f"Successfully processed {frame_idx - 1} frames. Saved: {output_json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MoveNet/PoseNet on a video file.")
    parser.add_argument("--input_video", type=str, required=True, help="Path to input .avi file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save output .json file")
    
    args = parser.parse_args()
    run_posenet_to_json(args.input_video, args.output_file)