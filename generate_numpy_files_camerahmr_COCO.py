import os
import re
import json
import joblib
import pickle
import numpy as np
import pandas as pd
import torch
import smplx

# ==========================================
# 0. SETUP & GLOBALS
# ==========================================
# Automatically choose GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. MODEL CONVERSION FUNCTIONS
# ==========================================

def wham_np(file_path):
    """Extracts 3D keypoints from WHAM output."""
    model = joblib.load(file_path)
    # Assuming output structure has 'kp3d' 
    numpy_output = model[0]["kp3d"][:, :17][:]
    return numpy_output

def posenet_np(file_path):
    """Extracts 2D keypoints from PoseNet JSON, handling empty/missing frames."""
    with open(file_path, "r") as f:
        poses_dict = json.load(f)
    
    np_frames = []
    
    # 1. Find the standard number of keypoints across the file (usually 17)
    max_kpts = 0
    for frame in poses_dict:
        pose = frame.get('pose')
        if pose and isinstance(pose, dict): 
            kpts = pose.get('keypoints', [])
            if len(kpts) > max_kpts:
                max_kpts = len(kpts)
                
    # If the file had absolutely no detections in any frame, return empty array
    if max_kpts == 0:
        return np.array([])

    # 2. Extract data and enforce uniform shape via padding
    for frame in poses_dict:
        try:
            post_frame = frame['pose']['keypoints']
            # Extract x, y coordinates
            parts = [list(x['position'].values()) for x in post_frame]
        except (KeyError, TypeError):
            # Catch missing 'pose' or 'keypoints' keys in the JSON
            parts = [] 
        
        # 3. Standardize the shape
        if len(parts) < max_kpts:
            # Pad missing keypoints with NaNs (so they don't skew your data later)
            # You can change np.nan to 0.0 if your pipeline prefers zeros
            padding = [[np.nan, np.nan]] * (max_kpts - len(parts))
            parts.extend(padding)
        elif len(parts) > max_kpts:
            # Truncate if there are anomalous extra keypoints
            parts = parts[:max_kpts]
            
        np_frames.append(parts)
    
    # Now it will safely convert to a numpy array without the inhomogeneous error
    np_out = np.array(np_frames)
    return np_out

def alpha_np(file_path, selected_person=0):
    """Extracts keypoints for a selected person from AlphaPose JSON."""
    alpha_dict = json.load(open(file_path, 'r'))

    def count_persons_frame():
        persons_frame_count = 0
        last_name = None
        persons_frame_arr_count = []

        for x in alpha_dict:
            if last_name is None:
                last_name = x["image_id"]
            elif x["image_id"] == last_name:
                persons_frame_count += 1
            else:
                persons_frame_arr_count.append(persons_frame_count+1)
                last_name = None
                persons_frame_count = 1
        
        persons_frame_arr_count.append(len(alpha_dict) - sum(persons_frame_arr_count))
        return persons_frame_arr_count

    def separate_persons():
        persons_frame_arr_count = count_persons_frame()
        max_count = max(persons_frame_arr_count)
        
        curr_frame = 0
        separated = []

        for persons_per_frame in persons_frame_arr_count:
            keypoints_arr = []
            for i in range(persons_per_frame):
                keypoints_arr.append(alpha_dict[curr_frame]["keypoints"])
                curr_frame += 1
            separated.append(keypoints_arr)
        
        persons_separated = [[] for _ in range(max_count)]
        
        for i, persons_per_frame in enumerate(persons_frame_arr_count):
            for j in range(persons_per_frame):
                persons_separated[j].append(separated[i][j])
    
        return persons_separated

    separated_persons = separate_persons()
    if selected_person >= len(separated_persons):
        print(f"Warning: Person {selected_person} not found in {file_path}. Returning None.")
        return None
        
    np_person = np.array(separated_persons[selected_person])
    organized_np = np.reshape(np_person, (np_person.shape[0], 17, 3))
    # Numpy format and remove c which is only certainty of prediction
    np_out = organized_np[:, :, 0:2]

    return np_out

def camera_np(file_path, model, J_regressor_wham=None, selected_person=0):
    """Extracts joints from CameraHMR SMPL parameters using a custom joint regressor."""
    def organize_camerahmr_torch(data_list):
        cpu_dev = "cpu"
        max_frame = max([entry['frame_idx'] for entry in data_list])
        max_person = max([entry['person_id_in_frame'] for entry in data_list])
                
        num_frames, num_people = max_frame + 1, max_person + 1
        first = data_list[0]
        d_betas  = first['smpl_params']['betas'].size
        d_pose   = first['smpl_params']['body_pose'].size
        d_orient = first['smpl_params']['global_orient'].size
        d_transl = first['full_cam_translation'].size

        storage = {
            'betas':         torch.zeros((num_people, num_frames, d_betas),  dtype=torch.float32, device=cpu_dev),
            'body_pose':     torch.zeros((num_people, num_frames, d_pose),   dtype=torch.float32, device=cpu_dev),
            'global_orient': torch.zeros((num_people, num_frames, d_orient), dtype=torch.float32, device=cpu_dev),
            'transl':        torch.zeros((num_people, num_frames, d_transl), dtype=torch.float32, device=cpu_dev),
            'mask':          torch.zeros((num_people, num_frames),           dtype=torch.bool,    device=cpu_dev)
        }

        for entry in data_list:
            p, f, s = entry['person_id_in_frame'], entry['frame_idx'], entry['smpl_params']
            storage['betas'][p, f]         = torch.from_numpy(s['betas']).float().view(-1)
            storage['body_pose'][p, f]     = torch.from_numpy(s['body_pose']).float().view(-1)
            storage['global_orient'][p, f] = torch.from_numpy(s['global_orient']).float().view(-1)
            storage['transl'][p, f]        = torch.from_numpy(entry['full_cam_translation']).float().view(-1)
            storage['mask'][p, f]          = True
        return storage

    @torch.no_grad()
    def generate_joints_storage(model, storage, J_regressor):
        model_dev = next(model.parameters()).device 
        
        output = model(
            betas=torch.flatten(storage['betas'], start_dim=0, end_dim=-2).to(model_dev),
            global_orient=torch.flatten(storage['global_orient'], start_dim=0, end_dim=-2).to(model_dev),
            body_pose=torch.flatten(storage['body_pose'], start_dim=0, end_dim=-2).to(model_dev),
        )
        
        if J_regressor is not None:
            # 1. Get standard SMPL joints first, this is to correct apperant offset in 2d projection
            # however, the fix does not seem to work....
            smpl_joints = output.joints
            
            # 2. Get your custom WHAM joints
            J_reg_dev = J_regressor.to(model_dev)
            regressed_joints = torch.matmul(J_reg_dev.unsqueeze(0), output.vertices)
            wham_joints = regressed_joints[:, :17, :]
            
            # 3. Calculate the difference between the two root joints (usually index 0)
            # This finds the physical offset introduced by the new regressor
            # smpl_pelvis = smpl_joints[:, 0:1, :]
            # wham_pelvis = wham_joints[:, 0:1, :]
            # root_offset = smpl_pelvis - wham_pelvis #does not seem to work
            
            # 4. Shift the WHAM joints so their root matches the SMPL root, then unflatten
            # wham_joints_aligned = wham_joints + root_offset
            wham_joints_aligned = wham_joints 
            all_joints_2 = wham_joints_aligned.unflatten(0, storage['betas'].shape[:-1])
        else:
            all_joints_2 = output.joints.unflatten(0, storage['betas'].shape[:-1])

        # Now it is safe to add the CameraHMR translation
        j = all_joints_2.detach().cpu().numpy() + storage['transl'].unsqueeze(2).detach().cpu().numpy()
        return j

    frames = joblib.load(file_path)
    organized_data = organize_camerahmr_torch(frames)
    all_joints = generate_joints_storage(model, organized_data, J_regressor_wham)
    
    if selected_person >= len(all_joints):
        return None
    return all_joints[selected_person]



def mediapipe_np(file_path):
    """Extracts 3D landmarks from MediaPipe output."""
    data = joblib.load(file_path)
    all_frames = []
    
    for frame_data in data:
        # Check if landmarks exist for this frame
        if 'pose_landmarks' in frame_data and len(frame_data['pose_landmarks']) > 0:
            landmarks = frame_data['pose_landmarks'][0]
            frame_coords = [[lm['x'], lm['y'], lm['z']] for lm in landmarks]
        else:
            # Handle empty frames appropriately (e.g., zeros or NaNs depending on your model size)
            frame_coords = [[0,0,0]] * 33 # Mediapipe has 33 landmarks
            
        all_frames.append(frame_coords)
        
    return np.array(all_frames)

def vitpose_np(file_path):
    """Extracts keypoints from ViTPose tracking results."""
    # Load the .pth file using joblib as specified
    vitpose_out = joblib.load(file_path)
    
    # Extract the keypoints from the first element in the loaded data
    np_out = vitpose_out[0]['keypoints']
    
    # Return as a numpy array
    return np.array(np_out)

# ==========================================
# 2. FILE DISCOVERY
# ==========================================

def find_files(root_directory, vicon_directory, camerahmr_directory, 
               posenet_directory, alphapose_directory, mediapipe_directory, vitpose_directory):
    
    columns = [
        'Subdirectory', 'Vicondirectory', 'Camerahmr_directory', 
        'Posenet_directory', 'Alphapose_directory', 'Mediapipe_directory', 'ViTPose_directory',
        'C3D File', 'xcp file', 'MOSH', 
        'video_cam1', 'video_cam2', 
        'WHAM_cam1', 'WHAM_cam2', 
        'camerahmr_cam1', 'camerahmr_cam2',
        'mediapipe_cam1', 'mediapipe_cam2',
        'posenet_cam1', 'posenet_cam2',
        'alphapose_cam1', 'alphapose_cam2',
        'vitpose_cam1', 'vitpose_cam2'
    ]
    results = []
    
    def normalize_name(name):
        return re.sub(r'\s+', ' ', name)

    # Pre-scan Lookups
    vicon_file_lookup = {v_file: v_subdir for v_subdir, _, v_files in os.walk(vicon_directory) for v_file in v_files}
    
    posenet_lookup = {}
    for subdir, _, files in os.walk(posenet_directory):
        folder_name = os.path.basename(subdir)
        if folder_name.endswith(".avi") and f"{os.path.splitext(folder_name)[0]}_results.json" in files:
            posenet_lookup[normalize_name(folder_name)] = os.path.join(subdir, f"{os.path.splitext(folder_name)[0]}_results.json")

    alphapose_lookup = {}
    for subdir, _, files in os.walk(alphapose_directory):
        for f in files:
            if f.endswith(".json"):
                alphapose_lookup[normalize_name(os.path.splitext(f)[0])] = os.path.join(subdir, f)

    mediapipe_lookup = {}
    for subdir, _, files in os.walk(mediapipe_directory):
        folder_name = os.path.basename(subdir)
        if folder_name.endswith(".avi") and f"{os.path.splitext(folder_name)[0]}_results.pkl" in files:
            mediapipe_lookup[normalize_name(folder_name)] = os.path.join(subdir, f"{os.path.splitext(folder_name)[0]}_results.pkl")

    vitpose_lookup = {}
    for subdir, _, files in os.walk(vitpose_directory):
        if "tracking_results.pth" in files:
            vitpose_lookup[normalize_name(os.path.basename(subdir))] = os.path.join(subdir, "tracking_results.pth")

    # Main Processing Loop
    for subdir, dirs, files in os.walk(root_directory):
        for file in files:
            if file.endswith(".c3d"):
                base_name = os.path.splitext(file)[0]
                base_name_pattern = re.sub(r'\s+', '_', base_name)
                c3d_name_pattern = normalize_name(base_name)
                
                derived_pkl = None
                derived_folders = []
                
                for item in os.listdir(subdir):
                    item_path = os.path.join(subdir, item)
                    if os.path.isfile(item_path) and item.endswith(".pkl") and re.match(f"{base_name_pattern}_stageii.pkl", item):
                        derived_pkl = item
                    elif os.path.isdir(item_path) and item.startswith(c3d_name_pattern):
                        derived_folders.append(item)

                matched_sets = []
                for wham_folder in derived_folders:
                    expected_avi = f"{wham_folder}.avi"
                    normalized_video_base = normalize_name(wham_folder)
                    
                    if expected_avi in vicon_file_lookup:
                        # Full paths resolution
                        wham_path = os.path.join(subdir, wham_folder, 'wham_output.pkl') # Update with actual WHAM filename
                        wham_path = wham_path if os.path.exists(wham_path) else None
                        
                        expected_hmr_path = os.path.join(camerahmr_directory, expected_avi, f"{wham_folder}_meshes.pkl")
                        final_hmr_path = expected_hmr_path if os.path.exists(expected_hmr_path) else None
                        
                        mediapipe_path = mediapipe_lookup.get(normalize_name(expected_avi))
                        posenet_path = posenet_lookup.get(normalize_name(expected_avi))
                        alphapose_path = alphapose_lookup.get(normalized_video_base)
                        vitpose_path = vitpose_lookup.get(normalized_video_base)
                        
                        matched_sets.append((
                            wham_path, expected_avi, final_hmr_path, mediapipe_path, 
                            posenet_path, alphapose_path, vitpose_path
                        ))
                
                matched_sets.sort()
                
                xcp_file = f"{base_name}.xcp"
                found_vicon_path = vicon_file_lookup.get(xcp_file, vicon_directory)
                xcp_file = xcp_file if xcp_file in vicon_file_lookup else None 
                
                # Append row
                results.append({
                        'Subdirectory': subdir,
                        'Vicondirectory': found_vicon_path,
                        'Camerahmr_directory': camerahmr_directory,
                        'Posenet_directory': posenet_directory,
                        'Alphapose_directory': alphapose_directory,
                        'Mediapipe_directory': mediapipe_directory,
                        'ViTPose_directory': vitpose_directory,
                        'C3D File': file,
                        'xcp file': xcp_file,
                        'MOSH': derived_pkl,
                        
                        'WHAM_cam1': matched_sets[0][0] if len(matched_sets) > 0 else None,
                        'video_cam1': matched_sets[0][1] if len(matched_sets) > 0 else None,
                        'camerahmr_cam1': matched_sets[0][2] if len(matched_sets) > 0 else None,
                        'mediapipe_cam1': matched_sets[0][3] if len(matched_sets) > 0 else None,
                        'posenet_cam1': matched_sets[0][4] if len(matched_sets) > 0 else None,
                        'alphapose_cam1': matched_sets[0][5] if len(matched_sets) > 0 else None,
                        'vitpose_cam1': matched_sets[0][6] if len(matched_sets) > 0 else None,
                        
                        'WHAM_cam2': matched_sets[1][0] if len(matched_sets) > 1 else None,
                        'video_cam2': matched_sets[1][1] if len(matched_sets) > 1 else None,
                        'camerahmr_cam2': matched_sets[1][2] if len(matched_sets) > 1 else None,
                        'mediapipe_cam2': matched_sets[1][3] if len(matched_sets) > 1 else None,
                        'posenet_cam2': matched_sets[1][4] if len(matched_sets) > 1 else None,
                        'alphapose_cam2': matched_sets[1][5] if len(matched_sets) > 1 else None,
                        'vitpose_cam2': matched_sets[1][6] if len(matched_sets) > 1 else None,
                    })
                
    results_df = pd.DataFrame(results, columns=columns)
    results_df.sort_values(by=['Subdirectory', 'C3D File'], inplace=True)
    return results_df


# ==========================================
# 3. PROCESSING & BATCH CONVERSION
# ==========================================

def process_and_save_numpy(df, output_folder, smpl_model, J_regressor_wham=None):
    """
    Iterates over the generated DataFrame, reads the file paths for each 
    camera and model, converts them to numpy arrays, and saves them.
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Mapping model prefixes to their respective parsing functions
    model_configs = {
        'WHAM': wham_np,
        'camerahmr': lambda path: camera_np(path, smpl_model, J_regressor_wham=J_regressor_wham, selected_person=0),
        'mediapipe': mediapipe_np,
        'posenet': posenet_np,
        'alphapose': lambda path: alpha_np(path, selected_person=0),
        'vitpose': vitpose_np
    }

    os.makedirs(output_folder, exist_ok=True)
    
    # Mapping model prefixes to their respective parsing functions
    model_configs = {
        'WHAM': wham_np,
        'camerahmr': lambda path: camera_np(path, smpl_model, J_regressor_wham=J_regressor_wham, selected_person=0),
        'mediapipe': mediapipe_np,
        'posenet': posenet_np,
        'alphapose': lambda path: alpha_np(path, selected_person=0),
        'vitpose': vitpose_np
    }
    
    for idx, row in df.iterrows():
        base_video_name = row['C3D File'].replace('.c3d', '')
        
        for cam in ['cam1', 'cam2']:
            for model_prefix, conversion_func in model_configs.items():
                if model_prefix == 'camerahmr':
                    col_name = f"{model_prefix}_{cam}"
                    file_path = row.get(col_name)
                    
                    if pd.notna(file_path) and file_path is not None and os.path.exists(file_path):
                        try:
                            # Convert to numpy format
                            np_array = conversion_func(file_path)
                            
                            if np_array is not None:
                                # Construct safe output filename e.g., 'video1_WHAM_cam1.npy'
                                out_filename = f"{base_video_name}_{model_prefix}3d_{cam}.npy"
                                out_path = os.path.join(output_folder, out_filename)
                                
                                np.save(out_path, np_array)
                                print(f"Saved: {out_path}")
                            else:
                                print(f"Failed to generate array for {file_path}")
                                
                        except Exception as e:
                            print(f"Error processing {col_name} for file {file_path}: {e}")

import argparse
import os
# [Keep your other imports here: smplx, pandas, etc.]

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    
    # Setup CLI argument parser
    parser = argparse.ArgumentParser(description="Process motion capture data directories.")
    parser.add_argument(
        '--basedir', 
        type=str, 
        required=True, 
        help="Base directory up to '.../Measuring with AI (Projectfolder)/intern/'"
    )
    args = parser.parse_args()

    base_dir = args.basedir.strip('"')

    # Load SMPL Model
    model_path = os.path.join(base_dir, "CMAS_VICON_Validation", "dechunk", "smpl_neutral_lbs_10_207_0_v1.0.0.pkl")
    try:
        mymodel = smplx.create(model_path, model_type='smpl', gender='neutral', 
                               use_face_contour=False, num_betas=10).to(device)
        print(f"SMPL model loaded successfully on device: {device}")
    except Exception as e:
        print(f"Warning: Could not load SMPL model from {model_path}. Error: {e}")
        mymodel = None

    # Load WHAM J_Regressor
    j_regressor_path = os.path.join(base_dir, "CMAS_VICON_Validation", "smplx", "J_regressor_wham.npy") # <--- UPDATE THIS PATH
    try:
        # Load as a torch tensor
        J_regressor_wham = torch.from_numpy(np.load(j_regressor_path)).float()
        print(f"WHAM joint regressor loaded successfully.")
    except Exception as e:
        print(f"Warning: Could not load WHAM joint regressor from {j_regressor_path}. Defaulting to SMPL joints. Error: {e}")
        J_regressor_wham = None

    base_dir = args.basedir.strip('\'"')
    base_dir = os.path.normpath(base_dir)
    base_dir = os.path.abspath(base_dir)

    print("\n" + "="*40)
    print(" PATH DIAGNOSTICS")
    print("="*40)
    print(f"Base Directory: {base_dir}")
    print(f"Base Dir Exists?: {os.path.exists(base_dir)}")

    # 2. Define specific directories safely
    ROOT_DIR = os.path.join(base_dir, "CMAS-VICON_Mosh_WHAM")
    VICON_DIR = os.path.join(base_dir, "CMAS VICON-2021")
    HMR_DIR = os.path.join(base_dir, "vicon_camerahmr")
    POSENET_DIR = os.path.join(base_dir, "vicon_posenet")
    ALPHA_DIR = os.path.join(base_dir, "vicon_alphapose")
    MEDIA_DIR = os.path.join(base_dir, "vicon_mediapipe")
    VIT_DIR = os.path.join(base_dir, "CMAS-VICON_Mosh_WHAM")
    OUTPUT_NPY_DIR = "./numpy_outputs"

    print(f"ROOT_DIR Target: {ROOT_DIR}")
    print(f"ROOT_DIR Exists?: {os.path.exists(ROOT_DIR)}")
    print("="*40 + "\n")

    # # Define your specific directories dynamically using the CLI input
    # ROOT_DIR = os.path.join(args.basedir, "CMAS-VICON_Mosh_WHAM")
    # VICON_DIR = os.path.join(args.basedir, "CMAS VICON-2021")
    # HMR_DIR = os.path.join(args.basedir, "vicon_camerahmr")
    # POSENET_DIR = os.path.join(args.basedir, "vicon_posenet")
    # ALPHA_DIR = os.path.join(args.basedir, "vicon_alphapose")
    # MEDIA_DIR = os.path.join(args.basedir, "vicon_mediapipe")
    # VIT_DIR = os.path.join(args.basedir, "CMAS-VICON_Mosh_WHAM")
    
    # Keeping output directory as is (relative to where the script is run)
    OUTPUT_NPY_DIR = r"C:\tmp_backup_hpe\numpy_outputs_camhmr3d_coco_pelivs_correction"

    print("Scanning directories and building DataFrame...")
    # Execute the file finder
    df_results = find_files(
        ROOT_DIR, VICON_DIR, HMR_DIR, 
        POSENET_DIR, ALPHA_DIR, MEDIA_DIR, VIT_DIR
    )
    
    print(f"Found {len(df_results)} records. Starting conversion to numpy...")
    
    # Run the batch conversion
    process_and_save_numpy(df_results, OUTPUT_NPY_DIR, smpl_model=mymodel, J_regressor_wham=J_regressor_wham)
    print("Processing complete.")