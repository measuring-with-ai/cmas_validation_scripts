import os
import re
import json
import joblib
import pickle
import numpy as np
import pandas as pd
import torch
import smplx
from smplx.lbs import vertices2joints
from pathlib import Path

root = Path(r'C:\Users\Maarten\Nextcloud')
JOINTS_REGRESSOR_WHAM = root / "Measuring with AI (Projectfolder)" / "intern" / "CMAS_VICON_Validation" / "smplx" / "J_regressor_wham.npy"

from load_as_amass_npz import load_as_amass_npz
# ==========================================
# 0. SETUP & GLOBALS
# ==========================================
# Automatically choose GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. MODEL CONVERSION FUNCTIONS
# ==========================================
from human_body_prior.body_model.body_model import BodyModel
import os.path as osp

def c2c(tensor):
    """Helper to convert torch tensors to numpy arrays if not already done."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor

def mosh_np(mosh_path, support_data_dir, model_cache):
    """
    Extracts 3D keypoints from MOSH output using BodyModel.
    Uses model_cache to avoid reloading the SMPL/SMPL-X model for every file.
    """
    # Note: Ensure `load_as_amass_npz` is imported in your script
    # from amass.data.prepare_data import load_as_amass_npz
    mosh_result = load_as_amass_npz(mosh_path, include_markers=True)
    
    gender = mosh_result['gender']
    
    # 1. Dynamically load/cache the BodyModel for the specific gender
    if gender not in model_cache:
        surface_model_fname = osp.join(support_data_dir, gender, 'model.npz')
        if not osp.exists(surface_model_fname):
            raise FileNotFoundError(f"Body model not found: {surface_model_fname}")
        
        num_betas = len(mosh_result['betas']) if 'betas' in mosh_result else 10
        num_dmpls = None if ('dmpls' in mosh_result) else None
        num_expressions = len(mosh_result['expression']) if 'expression' in mosh_result else None
        
        dmpl_fname = osp.join(support_data_dir, gender, 'dmpl.npz') if num_dmpls else None
        
        print(f"Loading BodyModel for gender: {gender}...")
        sm = BodyModel(
            bm_fname=surface_model_fname,
            num_betas=num_betas,
            num_expressions=num_expressions,
            num_dmpls=num_dmpls,
            dmpl_fname=dmpl_fname
        ).to(device)
        model_cache[gender] = sm
    
    sm = model_cache[gender]

    # 2. Determine time length from the MOSH pose sequence itself
    # 'pose_body' or 'root_orient' will define the number of frames (time_length)
    time_length = mosh_result['pose_body'].shape[0]

    # 3. Format parameters for the BodyModel
    if 'betas' in mosh_result:
        # If betas is 1D (e.g., shape (10,) or (16,)), repeat it for all frames
        if len(mosh_result['betas'].shape) == 1:
            mosh_result['betas'] = np.repeat(mosh_result['betas'][None], repeats=time_length, axis=0)

    body_keys = ['betas', 'trans', 'pose_body', 'root_orient', 'pose_hand']

    if 'v_template' in mosh_result:
        if len(mosh_result['v_template'].shape) == 2:
            mosh_result['v_template'] = np.repeat(mosh_result['v_template'][None], repeats=time_length, axis=0)
        body_keys += ['v_template']
        
    if 'expression' in mosh_result: # Adjusted check for expression
        body_keys += ['expression']
    if 'dmpls' in mosh_result:
        body_keys += ['dmpls']

    # Convert arrays to tensors and send to device
    surface_parms = {k: torch.Tensor(v).to(device) for k, v in mosh_result.items() if k in body_keys}

    # 4. Forward pass through the BodyModel
    with torch.no_grad():
        bm = sm(**surface_parms)
        Jtr = c2c(bm.Jtr)
    
    # 5. Select the first 22 joints
    mosh_selection = Jtr[:, :22, :]
    
    return mosh_selection

# TODO MV: this is not correct, wham keypoints should be generated with from the mesh regressor:
    # J_regressor_wham = torch.from_numpy(np.load(JOINTS_REGRESSOR_WHAM))
    # wham_selection = vertices2joints(J_regressor_wham, torch.from_numpy(wham_output[0]['verts']))

def wham_np(file_path):
    """Extracts 3D keypoints from WHAM output."""
    model = joblib.load(file_path)
    # Assuming output structure has 'kp3d' 
    J_regressor_wham = torch.from_numpy(np.load(JOINTS_REGRESSOR_WHAM))
    wham_selection = vertices2joints(J_regressor_wham, torch.from_numpy(model[0]['verts']))
    numpy_output = wham_selection[:, :17, :]
    return numpy_output

def posenet_np(file_path):
    """Extracts 2D keypoints from PoseNet JSON."""
    poses_dict = json.load(open(file_path, "r"))
    
    np_frames = []
    for frame in poses_dict:
        post_frame = frame['pose']['keypoints']
        # Extract x, y coordinates
        parts = [list(x['position'].values()) for x in post_frame]
        np_frames.append(parts)
    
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

def camera_np(file_path, model, selected_person=0):
    """Extracts joints from CameraHMR SMPL parameters."""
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
    def generate_joints_storage(model, storage):
        model_dev = next(model.parameters()).device 
        
        output = model(
            betas=torch.flatten(storage['betas'], start_dim=0, end_dim=-2).to(model_dev),
            global_orient=torch.flatten(storage['global_orient'], start_dim=0, end_dim=-2).to(model_dev),
            body_pose=torch.flatten(storage['body_pose'], start_dim=0, end_dim=-2).to(model_dev),
        )
        
        all_joints_2 = output.joints.unflatten(0, storage['betas'].shape[:-1])
        j = all_joints_2.detach().cpu().numpy() + storage['transl'].unsqueeze(2).detach().cpu().numpy()
        return j

    frames = joblib.load(file_path)
    organized_data = organize_camerahmr_torch(frames)
    all_joints = generate_joints_storage(model, organized_data)
    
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
def process_and_save_mosh(df, output_folder, support_data_dir):
    """
    Reads and converts ONLY the MOSH .pkl files into numpy arrays, 
    running the BodyModel forward pass to extract 3D keypoints.
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Cache to store loaded BodyModels by gender
    body_model_cache = {}
    
    for idx, row in df.iterrows():
        mosh_filename = row.get('MOSH')
        subdir = row.get('Subdirectory')
        
        if pd.notna(mosh_filename) and mosh_filename is not None and pd.notna(subdir):
            file_path = os.path.join(subdir, mosh_filename)
            base_video_name = row['C3D File'].replace('.c3d', '')
            
            if os.path.exists(file_path):
                try:
                    # Convert to numpy format using BodyModel
                    np_array = mosh_np(file_path, support_data_dir, body_model_cache)
                    
                    if np_array is not None:
                        out_filename = f"{base_video_name}_MOSH.npy"
                        out_path = os.path.join(output_folder, out_filename)
                        
                        np.save(out_path, np_array)
                        print(f"Saved: {out_path} with shape {np_array.shape}")
                    else:
                        print(f"Failed to generate array for {file_path}")
                        
                except Exception as e:
                    print(f"Error processing MOSH for file {file_path}: {e}")


def process_and_save_numpy(df, output_folder, smpl_model):
    """
    Iterates over the generated DataFrame, reads the file paths for each 
    camera and model, converts them to numpy arrays, and saves them.
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Mapping model prefixes to their respective parsing functions
    model_configs = {
        'WHAM': wham_np,
        # 'camerahmr': lambda path: camera_np(path, smpl_model, selected_person=0),
        # 'mediapipe': mediapipe_np,
        # 'posenet': posenet_np,
        # 'alphapose': lambda path: alpha_np(path, selected_person=0),
        # 'vitpose': vitpose_np
    }
    
    for idx, row in df.iterrows():
        base_video_name = row['C3D File'].replace('.c3d', '')
        
        for cam in ['cam1', 'cam2']:
            for model_prefix, conversion_func in model_configs.items():
                col_name = f"{model_prefix}_{cam}"
                file_path = row.get(col_name)
                
                if pd.notna(file_path) and file_path is not None and os.path.exists(file_path):
                    try:
                        # Convert to numpy format
                        np_array = conversion_func(file_path)
                        
                        if np_array is not None:
                            # Construct safe output filename e.g., 'video1_WHAM_cam1.npy'
                            out_filename = f"{base_video_name}_{model_prefix}_{cam}.npy"
                            out_path = os.path.join(output_folder, out_filename)
                            
                            np.save(out_path, np_array)
                            print(f"Saved: {out_path}")
                        else:
                            print(f"Failed to generate array for {file_path}")
                            
                    except Exception as e:
                        print(f"Error processing {col_name} for file {file_path}: {e}")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    
    SUPPORT_DATA_DIR = r'C:\Users\Maarten\OneDrive - Zuyd Hogeschool\Documents\Lectoraat\RAAKpubl_iDBPS\kick-off_2024_06_11\CMAS-VICON-keypoints\support_data\smplx'


    # Define your specific directories here
    ROOT_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\CMAS-VICON_Mosh_WHAM"
    VICON_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\CMAS VICON-2021"
    HMR_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\vicon_camerahmr"
    POSENET_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\vicon_posenet"
    ALPHA_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\vicon_alphapose"
    MEDIA_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\vicon_mediapipe"
    VIT_DIR = r"C:\Users\Maarten\Nextcloud\Measuring with AI (Projectfolder)\intern\CMAS-VICON_Mosh_WHAM"
    OUTPUT_NPY_DIR = r"C:\tmp_backup_hpe\numpy_outputs_wham3d"

    print("Scanning directories and building DataFrame...")
    # Execute the file finder
    df_results = find_files(
        ROOT_DIR, VICON_DIR, HMR_DIR, 
        POSENET_DIR, ALPHA_DIR, MEDIA_DIR, VIT_DIR
    )
    
    print(f"Found {len(df_results)} records. Starting conversion to numpy...")
    
    print("Starting conversion to numpy for MOSH files...")
    # process_and_save_mosh(df_results, OUTPUT_NPY_DIR, SUPPORT_DATA_DIR)
    process_and_save_numpy(df_results, OUTPUT_NPY_DIR, smpl_model='')
    print("Processing complete.")

    # Run the batch conversion
    # process_and_save_numpy(df_results, OUTPUT_NPY_DIR, smpl_model=mymodel)
    # print("Processing complete.")
