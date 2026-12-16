#(Group name:B14, 100464097, 100484344, 100436763, 100434904)
"""Preprocessing shared by training and the live game, so both build identical features"""
import math

#fingertip landmark numbers, in the same order as the columns used for training
FINGERTIPS = {
    "wrist_index_distance": 8,
    "wrist_thumb_distance": 4,
    "wrist_middle_distance": 12,
    "wrist_ring_distance": 16,
    "wrist_pinky_distance": 20,
}
FEATURE_NAMES = list(FINGERTIPS)

def add_features(values):
    """Takes the 63 landmark values and returns them with the 5 wrist distances added"""
    wrist = values[0:3]
    distances = [math.dist(wrist, values[tip * 3:tip * 3 + 3]) for tip in FINGERTIPS.values()]
    for tip in FINGERTIPS.values():
        result = list(values) + distances
    return result