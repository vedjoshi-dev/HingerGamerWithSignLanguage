import mediapipe as mp
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
import os
import pandas as pd



model_asset_path = "hand_landmarker.task"
fail_counter = 0

options = vision.HandLandmarkerOptions(base_options = python.BaseOptions(model_asset_path=model_asset_path), running_mode = vision.RunningMode.IMAGE, num_hands = 1)
landmarker = vision.HandLandmarker.create_from_options(options)
landmarker_list = []
failed = []


for person in os.listdir("Photos"):
    person_path = os.path.join("Photos", person)
    if not os.path.isdir(person_path):
        continue
    for letter in os.listdir(person_path):
        letter_path = os.path.join(person_path, letter)
        if not os.path.isdir(letter_path):
            continue
        for image in os.listdir(letter_path):
            if not image.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image_path = os.path.join(letter_path, image)
            mediapipe_image = mp.Image.create_from_file(image_path)
            result = landmarker.detect(mediapipe_image)
            if result.hand_landmarks == []:
                values = [0.0] * 63
                fail_counter += 1
                failed.append(image_path)
            else:
                values = []
                for item in result.hand_landmarks[0]:
                    values.append(item.x)
                    values.append(item.y)
                    values.append(item.z)
            label = letter[-1]
            landmarker_value = values + [label]
            landmarker_list.append(landmarker_value)
            #print(image_path, flush= True)

print("Number of fails: ", fail_counter)
columns = []
for i in range(21):
    for axis in ("x", "y", "z"):
        columns.append(f"{axis}{i}")
columns.append("label")


df = pd.DataFrame(landmarker_list, columns=columns)
df_to_csv = df.to_csv("landmarker.csv", index=False)
print(df.shape)
print(df.head())
print(df["label"].value_counts())

print(failed)
