import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose.Pose()

def extract_pose(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_pose.process(rgb)
    if not res.pose_landmarks:
        return None
    return np.array([[l.x, l.y] for l in res.pose_landmarks.landmark])
