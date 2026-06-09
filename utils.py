import numpy as np
from lxml import etree
import torch
# from pytorch3d.transforms import quaternion_to_matrix
import re

# copied code from pytorch3d so the dependency is not needed
def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = torch.div(2.0, (quaternions * quaternions).sum(-1))

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))

def natural_sort_key(s):
    '''
    Sorts list of strings with numbers in natural order (alphabetical and numerical)
    Example: ['item_1', 'item_2', 'item_10', 'stuff_1']
    '''
    s=str(s)
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]

def quat2mat(quat, scalar_idx=0):
    '''
    Converts quaternion to rotation matrix

    INPUT:
    - quat: quaternion. np.array of size 4
    - scalar_idx: index of scalar part of quaternion. Default: 0, sometimes 3

    OUTPUT:
    - mat: 3x3 rotation matrix
    '''

    if scalar_idx == 0:
        w, qx, qy, qz = np.array(quat)
    elif scalar_idx == 3:
        qx, qy, qz, w = np.array(quat)
    else:
        print('Error: scalar_idx should be 0 or 3')

    r11 = 1 - 2 * (qy**2 + qz**2)
    r12 = 2 * (qx*qy - qz*w)
    r13 = 2 * (qx*qz + qy*w)
    r21 = 2 * (qx*qy + qz*w)
    r22 = 1 - 2 * (qx**2 + qz**2)
    r23 = 2 * (qy*qz - qx*w)
    r31 = 2 * (qx*qz - qy*w)
    r32 = 2 * (qy*qz + qx*w)
    r33 = 1 - 2 * (qx**2 + qy**2)
    mat = np.array([r11, r12, r13, r21, r22, r23, r31, r32, r33]).reshape(3,3).T

    return mat

def read_vicon(vicon_path):
    '''
    Reads a Vicon .xcp calibration file 
    Returns 6 lists of size N (N=number of cameras)
    
    INPUTS: 
    - vicon_path: path to .xcp calibration file: string

    OUTPUTS:
    - ret: residual reprojection error in _mm_: list of floats
    - C: camera name: list of strings
    - S: image size: list of list of floats
    - D: distorsion: list of arrays of floats
    - K: intrinsic parameters: list of 3x3 arrays of floats
    - R: extrinsic rotation: list of 3x3 arrays of floats
    - T: extrinsic translation: list of arrays of floats
    '''

    root = etree.parse(vicon_path).getroot()
    ret, C, S, D, K, R, T = [], [], [], [], [], [], []
    vid_id = []
    
    # Camera name and image size
    for i, tag in enumerate(root.findall('Camera')):
        C += [tag.attrib.get('DEVICEID')]
        S += [[float(t) for t in tag.attrib.get('SENSOR_SIZE').split()]]
        ret += [float(tag.findall('KeyFrames/KeyFrame')[0].attrib.get('WORLD_ERROR'))]
        vid_id += [i]
        
    # Intrinsic parameters: distorsion and intrinsic matrix
    for cam_elem in root.findall('Camera'):
        try:
            dist = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('VICON_RADIAL2').split()[3:6]
        except:
            dist = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('VICON_RADIAL').split()
        D += [[float(d) for d in dist] + [0.0, 0.0, 0.0]]

        fu = float(cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('FOCAL_LENGTH'))
        fv = fu / float(cam_elem.attrib.get('PIXEL_ASPECT_RATIO'))
        cam_center = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('PRINCIPAL_POINT').split()
        cu, cv = [float(c) for c in cam_center]
        K += [np.array([fu, 0., cu, 0., fv, cv, 0., 0., 1.]).reshape(3,3)]

    # Extrinsic parameters: rotation matrix and translation vector
    for cam_elem in root.findall('Camera'):
        rot = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('ORIENTATION').split()
        R_quat = [float(r) for r in rot]
        # R_mat = quat2mat(R_quat, scalar_idx=3)
        # print(R_mat)
        Q = torch.tensor((R_quat[3],R_quat[0],R_quat[1],R_quat[2]))
        R_mat2 = quaternion_to_matrix(Q)
        # print(R_mat2)
        R += [R_mat2]

        trans = cam_elem.findall('KeyFrames/KeyFrame')[0].attrib.get('POSITION').split()
        #T += [[float(t)/1000 for t in trans]] #why divide by 1000???
        T += [[float(t) for t in trans]]

    # Camera names by natural order
    C_vid_id = [v for v in vid_id if ('VIDEO' or 'Video') in root.findall('Camera')[v].attrib.get('TYPE')]
    C_vid = [root.findall('Camera')[v].attrib.get('DEVICEID') for v in C_vid_id]
    C = sorted(C_vid, key=natural_sort_key)
    C_id_sorted = [i for v_sorted in C for i,v in enumerate(root.findall('Camera')) if v.attrib.get('DEVICEID')==v_sorted]
    S = [S[c] for c in C_id_sorted]
    D = [D[c] for c in C_id_sorted]
    K = [K[c] for c in C_id_sorted]
    R = [R[c] for c in C_id_sorted]
    T = [T[c] for c in C_id_sorted]

    return ret, C, S, D, K, R, T

def compute_transformation(A, B):
    
    """
    Computes the 4x4 transformation matrix (rotation + translation) 
    that aligns point set A to point set B.
    
    :param A: (N, 3) numpy array of source 3D points
    :param B: (N, 3) numpy array of target 3D points
    :return: 4x4 numpy array representing the transformation matrix
    """
    
    # Step 1: Compute centroids of A and B
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    
    # Step 2: Center the points (subtract centroids)
    A_centered = A - centroid_A
    B_centered = B - centroid_B
    
    # Step 3: Compute the covariance matrix
    H = np.dot(A_centered.T, B_centered)
    
    # Step 4: Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(H)
    
    # Step 5: Compute the rotation matrix
    R = np.dot(Vt.T, U.T)
    
    # Special reflection case (to ensure a right-handed coordinate system)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)
    
    # Step 6: Compute the translation vector
    t = centroid_B - np.dot(R, centroid_A)
    
    # Step 7: Construct the 4x4 transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    
    return T

def transform_points(T, points):
    """
    Apply a 4x4 transformation matrix to a set of 3D points (either a time series or a single frame).
    
    :param T: 4x4 transformation matrix
    :param points: (T, num_keypoints, 3) or (num_keypoints, 3) array of 3D points
    :return: Transformed points, maintaining the original shape
    """
    # Check if the input points are 2D (num_keypoints, 3), and if so, reshape to 3D (1, num_keypoints, 3)
    if points.ndim == 2:
        points = points[np.newaxis, :, :]  # Add a time dimension (T=1)

    T_steps, num_keypoints, _ = points.shape
    
    #Convert points to homogeneous coordinates (add a fourth column of ones)
    ones = np.ones((T_steps, num_keypoints, 1))
    points_hom = np.concatenate((points, ones), axis=-1)  # Shape: (T, num_keypoints, 4)
    
    #Apply the transformation matrix
    points_transformed_hom = np.einsum('ij,taj->tai', T, points_hom)
    
    transformed_points = points_transformed_hom[:, :, :3]
    
    if transformed_points.shape[0] == 1:
        return transformed_points[0]  # Remove the time dimension
    
    return transformed_points


def axis_angle_vector(u, v):
    # Compute the dot product and magnitudes
    dot_product = np.dot(u, v)
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)

    # Calculate the angle in radians
    theta = np.arccos(dot_product / (norm_u * norm_v))

    # Find the axis of rotation
    axis = np.cross(u, v)

    # Normalize the axis
    norm_axis = np.linalg.norm(axis)

    # If the norm of the axis is zero (i.e., u and v are parallel), set the axis to [0, 0, 0]
    axis_normalized = axis / norm_axis if norm_axis != 0 else np.array([0, 0, 0])

    # Create the 3-element axis-angle vector (angle is the norm of the rotation vector)
    axis_angle = axis_normalized * theta

    return axis_angle