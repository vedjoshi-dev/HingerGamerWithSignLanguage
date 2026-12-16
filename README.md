
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes findings from task6

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""
Task 6 – Sign Language Hand Landmark Data Analysis

Overview

The aim of Task 6 was to explore, clean and analyse the hand landmark dataset generated using MediaPipe. The analysis was used to understand the structure of the data, identify unsuccessful hand detections, investigate feature variation, and create additional features that could help distinguish between different hand gestures.

The dataset contains 26 gesture classes, represented by the letters A–Z.

Initial Dataset Exploration

The original dataset contained:
    1040 samples (rows).
    63 landmark coordinate features.
    1 label column identifying the gesture class.

Number of rows:  1040
Number of failed detections:  2
Number of successful rows 1038
Percentage of failed rows 0.19%

The x and y coordinates are normalised between 0 and 1, representing positions within the image. 
The z coordinates contain both positive and negative values because they represent relative depth rather than absolute distance. 
Therefore, negative z values are valid observations and should not automatically be treated as outliers. The feature with the lowest standard deviation was z0 (7.559093e-07). 
Its minimum and maximum values were extremely close to zero, indicating almost no variation across the samples. 
However, this feature will be retained because low variation does not necessarily mean that a feature is irrelevant or useless..

Identifying and Removing Failed Detections

Removing the 2 failed detections reduced the typical spread of the x and y axes, while the z axis experienced very little change. 
This demonstrates that failed detections influenced the statistical distribution of the landmark coordinates, 
making the cleaned dataset more representative of successfully detected hands.

Feature Engineering 
![Distance Feature](images/Average_Fingertip_Distance_Bar.png)

Five additional features were created by calculating the 3D Euclidean distance between the wrist landmark and each fingertip 
(thumb, index, middle, ring and pinky). These features provide measurements of finger extension relative to the wrist.
The average distances were calculated for each gesture class and visualised using a grouped bar chart. The results showed that different 
gestures produced different distance patterns. Some gestures had similar measurements, while others showed noticeable differences across 
the five features.
Combining these five features provides the machine learning model with additional information about hand shape and finger positions. 
This may help distinguish between gestures more effectively than using a single distance feature.

Class Distribution
![Class Distribution Across 26 Gestures](images/Class_Distribution_Bar.png)
This bar chart shows the class distribution and how many samples are in each class. The maximum difference between classes is 1 sample.
Although having more samples in one class means that the training model will have bias towards the class with more samples, a difference of 1 is too small to make
any modifications to the class distribution

Duplicate Sample Analysis

every value in our datatset was unique and that there are no duplicates

Outlier Investiagtion
![](images/Wrist_Ring_Distance_Box.png)
The five engineered distance features were investigated for potential outliers using the Interquartile Range (IQR) method. The IQR method identified 100 potential outliers, in which 79 of them came from the wrist to ring finger distances. The boxplot shows that
the outlier values where predominantly above the upper whisker. However these 67 values are legitimate variations of hand gestures rather than
incorrect mediapipe detections, therefore we will retain the data with the outliers.

Label Encoding

We have Created a new column which contains the numerical representations of each of the labels. These are just class identifiers and have no relationship to the shape of hand gestures. The ord() function converts a character into its Unicode code point

Preparing the dataset for machine learning

X - input features contains:
    all 63 mediapipe landmark coordinaet features
    all 5 engineered distance features

y - Target labels

    The encoded_labels column is used as a target. This is the gesture class that the model is trying to predict.

    The original label column is excluded from X because it would give the model access to the answer that it is supposed to predict 