import cv2
import mediapipe as mp
import json
import argparse
import os

# Map the expected part names to MediaPipe Pose landmark indices
KEYPOINT_MAPPING = {
    "nose": 0,
    "leftEye": 2,      # MediaPipe has inner/center/outer, using center
    "rightEye": 5,     # MediaPipe has inner/center/outer, using center
    "leftEar": 7,
    "rightEar": 8,
    "leftShoulder": 11,
    "rightShoulder": 12,
    "leftElbow": 13,
    "rightElbow": 14,
    "leftWrist": 15,
    "rightWrist": 16,
    "leftHip": 23,
    "rightHip": 24,
    "leftKnee": 25,
    "rightKnee": 26,
    "leftAnkle": 27,
    "rightAnkle": 28
}

def run_blazepose_to_json(input_video_path, output_json_path):
    mp_pose = mp.solutions.pose
    
    # model_complexity=2 is the most accurate (heavy) BlazePose model
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video_path}")
        return

    all_frames_data = []
    frame_idx = 1  # 1-based index to match "frame_0001.png"

    print(f"Processing: {input_video_path}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Get video dimensions to convert normalized coordinates to pixel values
        h, w, _ = frame.shape
        
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        # Format the frame name exactly like the example
        frame_filename = f"frame_{frame_idx:04d}.png"
        
        frame_data = {
            "frame": frame_filename,
            "pose": {
                "score": 0.0,
                "keypoints": []
            }
        }

        # Extract mapped landmarks if a person is detected
        if results.pose_landmarks:
            keypoints_list = []
            total_score = 0.0
            landmarks = results.pose_landmarks.landmark
            
            for part_name, mp_idx in KEYPOINT_MAPPING.items():
                lm = landmarks[mp_idx]
                score = float(lm.visibility)
                total_score += score
                
                keypoints_list.append({
                    "score": score,
                    "part": part_name,
                    "position": {
                        "x": float(lm.x * w), # Un-normalize X
                        "y": float(lm.y * h)  # Un-normalize Y
                    }
                })
            
            # Calculate average score for the overall pose
            avg_score = total_score / len(KEYPOINT_MAPPING)
            
            frame_data["pose"]["score"] = avg_score
            frame_data["pose"]["keypoints"] = keypoints_list

        all_frames_data.append(frame_data)
        frame_idx += 1

    cap.release()
    pose.close()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    # Save results to JSON with indentation for readability
    with open(output_json_path, 'w') as f:
        json.dump(all_frames_data, f, indent=2)
        
    print(f"Finished processing {frame_idx - 1} frames. Saved to: {output_json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MediaPipe BlazePose and output COCO-formatted JSON.")
    parser.add_argument("--input_video", type=str, required=True, help="Path to the input .avi video")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output .json file")
    
    print("starting")
    args = parser.parse_args()
    run_blazepose_to_json(args.input_video, args.output_file)