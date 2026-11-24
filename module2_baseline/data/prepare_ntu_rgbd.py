"""
NTU RGB+D Sitting & Desk Interaction Dataset Preparation Utility.
Checks for local NTU RGB+D .skeleton files, maps them to Module 1 16-D format,
and documents download/access instructions.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
NTU_DIR = WORKSPACE_ROOT / "module2_baseline" / "data" / "ntu_rgbd"

# Sitting / Desk action classes in NTU RGB+D
NTU_SITTING_ACTIONS = {
    28: "sit down",
    29: "stand up",
    30: "check time (watch)",
    31: "rub two hands",
    32: "nod head/bow",
    33: "shake head",
    34: "wipe face",
    35: "salute",
    36: "put the palms together",
    37: "cross hands in front",
    38: "sneeze/cough",
    81: "write",
    82: "play phone/tablet",
    83: "type on a keyboard",
    102: "yawn",
}

# NTU joint index mapping to anatomical names
# NTU skeleton has 25 3D joints per person:
# 1: base of spine, 2: middle of spine, 3: neck, 4: head
# 5: left shoulder, 6: left elbow, 7: left wrist, 8: left hand
# 9: right shoulder, 10: right elbow, 11: right wrist, 12: right hand
# 13: left hip, 14: left knee, 15: left ankle, 16: left foot
# 17: right hip, 18: right knee, 19: right ankle, 20: right foot
# 21: spine at shoulder, 22: tip of left hand, 23: left thumb, 24: tip of right hand, 25: right thumb
NTU_JOINT_MAP = {
    4: "nose",           # approximated by head center
    5: "left_shoulder",
    9: "right_shoulder",
    6: "left_elbow",
    10: "right_elbow",
    7: "left_wrist",
    11: "right_wrist",
}


def check_local_ntu_dataset() -> bool:
    """Checks whether local NTU RGB+D skeleton files exist."""
    NTU_DIR.mkdir(parents=True, exist_ok=True)
    skeleton_files = list(NTU_DIR.glob("*.skeleton"))
    print(f"[NTU RGB+D Check] Directory: {NTU_DIR}")
    print(f"[NTU RGB+D Check] Found {len(skeleton_files)} .skeleton files.")

    if len(skeleton_files) == 0:
        print("\n" + "=" * 70)
        print("NTU RGB+D DATASET ACCESS INSTRUCTIONS:")
        print("=" * 70)
        print("1. NTU RGB+D 120 requires a research license agreement.")
        print("   Apply at: https://rose1.ntu.edu.sg/dataset/actionRecognition/")
        print("2. Once approved, download 'nturgbd_skeletons_s001_to_s017.zip'.")
        print("3. Filter the sitting actions (A028, A030, A081, A082, A083, A102).")
        print(f"4. Extract the matching .skeleton files into: {NTU_DIR}")
        print("5. Re-run this script to automatically parse and append NTU sequences.")
        print("=" * 70 + "\n")
        return False
    return True


def parse_ntu_skeleton_file(file_path: Path) -> Optional[np.ndarray]:
    """Parse single NTU .skeleton file into (T, 25, 3) joint coordinates."""
    try:
        with open(file_path, "r") as f:
            lines = f.readlines()
        num_frames = int(lines[0].strip())
        current_line = 1
        frames_joints = []

        for _ in range(num_frames):
            body_count = int(lines[current_line].strip())
            current_line += 1
            if body_count == 0:
                continue

            # Take the primary tracked body
            current_line += 1  # skip body info line
            joint_count = int(lines[current_line].strip())
            current_line += 1

            joints = []
            for _ in range(joint_count):
                parts = lines[current_line].strip().split()
                # x, y, z are first 3 numbers
                joints.append([float(parts[0]), float(parts[1]), float(parts[2])])
                current_line += 1
            frames_joints.append(joints)

            # Skip any secondary bodies
            for _ in range(1, body_count):
                current_line += 1
                jc = int(lines[current_line].strip())
                current_line += 1 + jc

        return np.array(frames_joints, dtype=np.float32) if frames_joints else None
    except Exception as e:
        print(f"Error reading {file_path.name}: {e}")
        return None


if __name__ == "__main__":
    check_local_ntu_dataset()
