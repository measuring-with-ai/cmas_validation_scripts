import numpy as np

limbs  = np.array([
    # Body
    [0, 1],   # pelvis → left_hip
    [0, 2],   # pelvis → right_hip
    [0, 3],   # pelvis → spine1
    [1, 4],   # left_hip → left_knee
    [2, 5],   # right_hip → right_knee
    [3, 6],   # spine1 → spine2
    [4, 7],   # left_knee → left_ankle
    [5, 8],   # right_knee → right_ankle
    [6, 9],   # spine2 → spine3
    [7, 10],  # left_ankle → left_foot
    [8, 11],  # right_ankle → right_foot
    [9, 12],  # spine3 → neck
    [9, 13],  # spine3 → left_collar
    [9, 14],  # spine3 → right_collar
    [12, 15], # neck → head

    # Arms
    [13, 16], # left_collar → left_shoulder
    [14, 17], # right_collar → right_shoulder
    [16, 18], # left_shoulder → left_elbow
    [17, 19], # right_shoulder → right_elbow
    [18, 20], # left_elbow → left_wrist
    [19, 21]  # right_elbow → right_wrist
])

limbswham = np.array([[0,1],
         [0,2],
         [1,3],
         [2,4],
         [0,5],
         [0,6],
         [5,7],
         [7,9],
         [6,8],
         [8,10],
         [0,11],
         [0,12],
         [11,13],
         [12,14],
         [13,15],
         [14,16]
         ])
limbsvicon = np.array([[0,1],
         [2,4],
         [3,4],
         [4,6],
         [6,9],
         [6,16],
         [4,5],
         [6,7],
         [9,10],
         [10,11],
         [11,12],
         [12,14],
         [16,17],
         [17,18],
         [18,19],
         [19,20],
         [7,26],
         [7,25],
         [24,26],
         [23,25],
         [23,27],
         [27,29],
         [29,30],
         [24,33],
         [33,34],
         [34,35],
         [35,36],
         [36,38],
         [30,32]
         ])

limbsvicon = np.array([
    # Head
    [0, 1],   # LFHD ↔ RFHD
    [0, 2],   # LFHD ↔ LBHD
    [1, 3],   # RFHD ↔ RBHD
    [2, 4],   # LBHD ↔ C7
    [3, 4],   # RBHD ↔ C7

    # Spine & Torso
    [4, 5],   # C7 ↔ T10
    [4, 6],   # C7 ↔ CLAV
    [6, 7],   # CLAV ↔ STRN
    [7, 23],  # STRN ↔ LASI
    [7, 24],  # STRN ↔ RASI
    [23, 25], # LASI ↔ LPSI
    [24, 26], # RASI ↔ RPSI
    [25, 26], # LPSI ↔ RPSI

    # Left Arm
    [6, 9],   # CLAV ↔ LSHO
    [9, 11],  # LSHO ↔ LELB
    [11, 12], # LELB ↔ LFRM
    [12, 13], # LFRM ↔ LWRA
    [13, 14], # LWRA ↔ LWRB
    [14, 15], # LWRB ↔ LFIN

    # Right Arm
    [6, 16],  # CLAV ↔ RSHO
    [16, 18], # RSHO ↔ RELB
    [18, 19], # RELB ↔ RFRM
    [19, 20], # RFRM ↔ RWRA
    [20, 21], # RWRA ↔ RWRB
    [21, 22], # RWRB ↔ RFIN

    # Left Leg
    [23, 27], # LASI ↔ LTHI
    [27, 28], # LTHI ↔ LKNE
    [28, 29], # LKNE ↔ LTIB
    [29, 30], # LTIB ↔ LANK
    [30, 31], # LANK ↔ LHEE
    [30, 32], # LANK ↔ LTOE

    # Right Leg
    [24, 33], # RASI ↔ RTHI
    [33, 34], # RTHI ↔ RKNE
    [34, 35], # RKNE ↔ RTIB
    [35, 36], # RTIB ↔ RANK
    [36, 37], # RANK ↔ RHEE
    [36, 38], # RANK ↔ RTOE
])

coco_names =  [
        "nose",      # 0
        "leye",      # 1
        "reye",      # 2
        "lear",      # 3
        "rear",      # 4
        "lshoulder", # 5
        "rshoulder", # 6
        "lelbow",    # 7
        "relbow",    # 8
        "lwrist",    # 9
        "rwrist",    # 10
        "lhip",      # 11
        "rhip",      # 12
        "lknee",     # 13
        "rknee",     # 14
        "lankle",    # 15
        "rankle",    # 16
    ]

smpl_names =  [
        'hips',            # 0
        'leftUpLeg',       # 1
        'rightUpLeg',      # 2
        'spine',           # 3
        'leftLeg',         # 4
        'rightLeg',        # 5
        'spine1',          # 6
        'leftFoot',        # 7
        'rightFoot',       # 8
        'spine2',          # 9
        'leftToeBase',     # 10
        'rightToeBase',    # 11
        'neck',            # 12
        'leftShoulder',    # 13
        'rightShoulder',   # 14
        'head',            # 15
        'leftArm',         # 16
        'rightArm',        # 17
        'leftForeArm',     # 18
        'rightForeArm',    # 19
        'leftHand',        # 20
        'rightHand',       # 21
        'leftHandIndex1',  # 22
        'rightHandIndex1', # 23
    ]

limbs_smpl =  np.array(
        [
            [ 0, 1 ],
            [ 0, 2 ],
            [ 0, 3 ],
            [ 1, 4 ],
            [ 2, 5 ],
            [ 3, 6 ],
            [ 4, 7 ],
            [ 5, 8 ],
            [ 6, 9 ],
            [ 7, 10],
            [ 8, 11],
            [ 9, 12],
            [ 9, 13],
            [ 9, 14],
            [12, 15],
            [13, 16],
            [14, 17],
            [16, 18],
            [17, 19],
            [18, 20],
            [19, 21],
            [20, 22],
            [21, 23],
        ]
    )

smpl_to_common = np.array([1,
2,
4,
5,
7,
8,
16,
17,
18,
19,
20,
21])

coco_to_common = np.array([11,
12,
13,
14,
15,
16,
5,
6,
7,
8,
9,
10])

limbs_common = np.array([[0,2],
                         [1,3],
                         [2,4],
                         [3,5],
                         [6,8],
                         [7,9],
                         [8,10],
                         [9,11],
                         [0,6],
                         [1,7],
                         [0,1],
                         [6,7]])

common_angles = np.array([
    [6,8,10],
    [7,9,11],
    [6,7,9],
    [7,6,8],
    [0,2,4],
    [1,3,5],
    [0,1,3],
    [1,0,2]])