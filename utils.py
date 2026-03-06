import numpy as np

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