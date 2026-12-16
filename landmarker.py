#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes MediaPipe process for task 5

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""

import mediapipe as mp
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
import os
import pandas as pd



model_asset_path = "hand_landmarker.task"
# Counts how many images MediaPipe could not find a hand in
fail_counter = 0

# Settings for the landmarker: which model to load, image mode (single still photos, not video) and at most one hand per image
options = vision.HandLandmarkerOptions(base_options = python.BaseOptions(model_asset_path=model_asset_path), running_mode = vision.RunningMode.IMAGE, num_hands = 1)
# Create the landmarker from those settings. This loads the model, so it is done once here and not once per image
landmarker = vision.HandLandmarker.create_from_options(options)
landmarker_list = [] # hold one row per image
failed = [] # paths of images where the hand is not detected


for person in os.listdir("Photos"):
    person_path = os.path.join("Photos", person)
    #Skips non-folders 
    if not os.path.isdir(person_path):
        continue
    for letter in os.listdir(person_path):
        letter_path = os.path.join(person_path, letter)
        #Skips non-folders in the persons folder
        if not os.path.isdir(letter_path):
            continue
        for image in os.listdir(letter_path):
            #Skips non-image files so it doesnt crash the loader
            if not image.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image_path = os.path.join(letter_path, image)
            #Load the photo as a MediaPipe image and run hand detection on it
            mediapipe_image = mp.Image.create_from_file(image_path)
            result = landmarker.detect(mediapipe_image)
            #if there is no hand detection found, use 63 zeroes and keep the row, and record the path in failed to be handled in task 6
            if result.hand_landmarks == []:
                values = [0.0] * 63
                fail_counter += 1
                failed.append(image_path)
            else:
                #if the hand is found then take the first hands 21 landmarks only and flatten them into a list
                values = []
                for item in result.hand_landmarks[0]:
                    values.append(item.x) #normalised position values
                    values.append(item.y) #normalised position values
                    values.append(item.z)# estimated depth
            label = letter[-1] #take character from folder name
            landmarker_value = values + [label]
            landmarker_list.append(landmarker_value) # append one row = 63 coordinates + label

print("Number of fails: ", fail_counter)
#building the table of feature columns and label
columns = []
for i in range(21):
    for axis in ("x", "y", "z"):
        columns.append(f"{axis}{i}")
columns.append("label")

#create dataframe, one row per image
df = pd.DataFrame(landmarker_list, columns=columns)
df_to_csv = df.to_csv("landmarker.csv", index=False) # save table to csv file

