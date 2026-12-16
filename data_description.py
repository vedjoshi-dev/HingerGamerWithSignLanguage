#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

A file that contains the description of the data from the landmarker.csv file

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#reading the csv file created in task 5
df = pd.read_csv("landmarker.csv")
#print(df['label'].value_counts())
#droping the label column and creating a feature table
data = df.drop(['label'], axis = 1)
features = df[data.columns]


desc = features.describe() #returns count, min, max, mean etc of each feature


results = {} # dictionary to store spread and range etc
for axis in ("x", "y", "z"): #checks if the column is either in x, y, z
    cols = []
    for col in desc.columns:
        if col.startswith(axis):# if it starts with either x or y or z then append it to column list
            cols.append(col)

    axis_max = np.max(desc.loc["max", cols]) #calculate overall max
    axis_min = np.min(desc.loc["min", cols])# overall min
    axis_std = np.mean(desc.loc["std", cols])#overall std
    results[axis] = {
        "Overall_Max": axis_max,
        "Overall_Min": axis_min,
        "Typical_Spread": axis_std,
        "Typical_range": np.mean(desc.loc["max", cols] - desc.loc["min", cols])
    }
value_df = pd.DataFrame(results) # create dataframe of these results and transpose it
value_df_T = value_df.T
print(value_df_T)
n_rows = len(features)
n_failed = features.eq(0).all(axis=1).sum()
n_perc = (n_failed / n_rows) * 100

#return how many rows had failed detections
print("Number of rows: ", n_rows)
print("Number of failed detections: ", n_failed)
print("Number of successful rows", n_rows - n_failed)
print(f"Percentage of failed rows {n_perc:.2f}%")

df_cleaned = df[~(features.eq(0).all(axis=1))].copy() # removing the failed detections from the dataset
features_cleaned = df[df_cleaned.columns]
desc_cleaned = df_cleaned.describe()
#print(desc_cleaned.loc["count"])
#print(desc_cleaned.shape)
compare_min = desc_cleaned.loc["min"] - desc.loc["min"]# comparing before and after values for min and max to see the changes 
compare_mean = desc_cleaned.loc["mean"] - desc.loc["mean"]
print(f"The min comparison is {compare_min} and the mean comparison is {compare_mean}")

"""Removing failed detections resulted in small changes to the minimum and mean values across the landmark features. 
The mean values changed in both positive and negative directions depending on the coordinate values. 
This is because failed detections contained zero values, which were included in the original calculations and influenced the averages. 
Removing these rows therefore provides a more representative summary of successfully detected hand landmarks."""

"""The x and y coordinates are normalised between 0 and 1, representing positions within the image. 
The z coordinates contain both positive and negative values because they represent relative depth rather than absolute distance. 
Therefore, negative z values are valid observations and should not automatically be treated as outliers."""

cleaned_results = {}
for axis in ("x", "y", "z"):
    cols = []
    for col in desc_cleaned.columns:
        if col.startswith(axis):
            cols.append(col)
#calculating the distribution of the cleaned dataset
    axis_cleaned_std = np.mean(desc_cleaned.loc["std", cols])
    cleaned_results[axis] = {
        "Typical Spread": axis_cleaned_std
    }
cleaned_value_df = pd.DataFrame(cleaned_results)
cleaned_value_df_T = cleaned_value_df.T
print(cleaned_value_df_T)

"""The largest spread was in the y axis (0.119377)
The smallest spread was in the z axis (0.084381)
Removing the failed detections reduced the typical spread of the x and y axis noticeably, while as z axis change was very little"""

smallest = desc_cleaned.loc["std"].sort_values()
print(smallest[:5])

"""The feature with the lowest standard deviation was z0 (7.559093e-07). 
Its minimum and maximum values were extremely close to zero, indicating almost no variation across the samples. 
However, this feature will be retained because low variation does not necessarily mean that a feature is irrelevant or useless."""

"""Removing the 2 failed detections reduced the typical spread of the x and y coordinates, while the z coordinate remained almost unchanged. 
The cleaned dataset provides a more reliable representation of successfully detected hand landmarks because rows containing zero values from 
failed detections no longer distort the statistical calculations."""

"""The x and y axes represent the normalised image coordinates, while the z axis represents estimated depth relative to a reference point. 
In the dataset, x ranged from 0 to 0.925, y ranged from 0 to 0.995, and z ranged from -0.879 to 0.337. 
The y axis had the greatest typical spread, while the z axis had the lowest. 
The feature z0 had the lowest standard deviation (7.559093e-07), indicating almost no variation across the samples. 
Removing the 19 failed detections reduced the typical spread of the x and y axes, while the z axis experienced very little change. 
This demonstrates that failed detections influenced the statistical distribution of the landmark coordinates, 
making the cleaned dataset more representative of successfully detected hands."""
 # creating 5 distance features and calculating the mean of the values in each feature
df_cleaned.loc[:, "wrist_index_distance"] = np.sqrt((df_cleaned["x8"] - df_cleaned["x0"]) ** 2 + (df_cleaned["y8"] - df_cleaned["y0"]) ** 2 + (df_cleaned["z8"] - df_cleaned["z0"]) ** 2)
df_cleaned.loc[:, "wrist_thumb_distance"] = np.sqrt((df_cleaned["x4"] - df_cleaned["x0"]) ** 2 + (df_cleaned["y4"] - df_cleaned["y0"]) ** 2 + (df_cleaned["z4"] - df_cleaned["z0"]) ** 2)
df_cleaned.loc[:, "wrist_middle_distance"] = np.sqrt((df_cleaned["x12"] - df_cleaned["x0"]) ** 2 + (df_cleaned["y12"] - df_cleaned["y0"]) ** 2 + (df_cleaned["z12"] - df_cleaned["z0"]) ** 2)
df_cleaned.loc[:, "wrist_ring_distance"] = np.sqrt((df_cleaned["x16"] - df_cleaned["x0"]) ** 2 + (df_cleaned["y16"] - df_cleaned["y0"]) ** 2 + (df_cleaned["z16"] - df_cleaned["z0"]) ** 2)
df_cleaned.loc[:, "wrist_pinky_distance"] = np.sqrt((df_cleaned["x20"] - df_cleaned["x0"]) ** 2 + (df_cleaned["y20"] - df_cleaned["y0"]) ** 2 + (df_cleaned["z8"] - df_cleaned["z0"]) ** 2)
#print(df_cleaned["wrist_index_distance"].describe())
label_group = df_cleaned.groupby("label")
index_mean = label_group["wrist_index_distance"].mean()
thumb_mean = label_group["wrist_thumb_distance"].mean()
middle_mean = label_group["wrist_middle_distance"].mean()
ring_mean = label_group["wrist_ring_distance"].mean()
pinky_mean = label_group["wrist_pinky_distance"].mean()
means = pd.concat([index_mean, thumb_mean, middle_mean, ring_mean, pinky_mean], axis=1)
print(means) # dataframe of means

#plot bar graph of results 
means.plot(kind="bar", figsize = (18, 9))

plt.title("Average Fingertip Distances by Gestures")
plt.xlabel("Gesture")
plt.ylabel("Average Distance")
plt.legend(title="Distance Feature")
plt.show()
plt.savefig("Average_Fingertip_Distance_Bar.png", dpi=150)

"""Feature Engineering - Additional Distance Features:
Five additional features were created by calculating the 3D Euclidean distance between the wrist landmark and each fingertip 
(thumb, index, middle, ring and pinky). These features provide measurements of finger extension relative to the wrist.
The average distances were calculated for each gesture class and visualised using a grouped bar chart. The results showed that different 
gestures produced different distance patterns. Some gestures had similar measurements, while others showed noticeable differences across 
the five features.
Combining these five features provides the machine learning model with additional information about hand shape and finger positions. 
This may help distinguish between gestures more effectively than using a single distance feature."""

#plotting bar graph of the class distribution
values = df_cleaned["label"].value_counts()
values.plot(kind="bar", figsize=(18, 9))
plt.title("Class Distribution")
plt.xlabel("Gesture Class")
plt.ylabel("Number of Samples")
plt.legend(title="Class Distribution Across 26 Gestures")
plt.show()
plt.savefig("Class_Distribution_Bar.png", dpi=150)

"""This bar chart shows the class distribution and how many samples are in each class. The maximum difference between classes is 5 samples.
Although having more samples in one class means that the training model will have bias towards the class with more samples, a difference of 5 is too small to make
any modifications to the class distribution"""

print(df_cleaned.duplicated().sum()) #total of duplicates in the dataset 

"""This shows that every value in our datatset was unique and that there are no duplicates"""
#investigating for outliers using the IQR method
outliers = []
for item in ("wrist_thumb_distance", "wrist_middle_distance", "wrist_ring_distance", "wrist_pinky_distance"):
    Q1 =  df_cleaned[item].quantile(0.25)
    Q3 = df_cleaned[item].quantile(0.75)
    IQR = Q3 - Q1
    LB = Q1 - (1.5 * IQR)
    UB = Q3 + (1.5 * IQR)
    for value in df_cleaned[item]: # checking if the values in the feature distances are outside the IQR boundary
        if value > UB or value < LB:
            outliers.append((item, value))
print(outliers)
print(len(outliers))

#creating a boxplot of the wrist to ring distance feature to show the outliers
plt.boxplot(df_cleaned["wrist_ring_distance"], vert=False, patch_artist=True)
plt.title("Distribution of Wrist to Ring Finger")
plt.ylabel("wrist_ring_distance")
plt.show()
plt.savefig("Wrist_Ring_Distance_Box.png")

"""The IQR method identified 100 potential outliers, in which 79 of them came from the wrist to ring finger distances. The boxplot shows that
the outlier values where predominantly above the upper whisker. However these 67 values are legitimate variations of hand gestures rather than
incorrect mediapipe detections, therefore we will retain the data with the outliers"""
# converts labels into numerical representations for machine learning models that use numerical targets
num_vals = list(map(ord, df_cleaned["label"]))
df_cleaned["encoded_labels"] = num_vals
print(df_cleaned[["label", "encoded_labels"]].head())
print(df_cleaned.groupby("label")["encoded_labels"].first())

"""We have Created a new column which contains the numerical representations of each of the labels. 
These are just class identifiers and have no relationship to the shape of hand gestures"""

#Saving cleaned dataset 
df_cleaned.to_csv("cleaned_dataset.csv", index=False)