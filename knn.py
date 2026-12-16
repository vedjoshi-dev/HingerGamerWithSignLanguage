#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes knn classifier functions for Task 7

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""


import math

def getEuclidean(v1,v2):
    total = 0
    for i in range (len(v1)):
        total = total + ((v1[i] - v2[i]) **2)
    return math.sqrt(total)

def getManhattan(v1,v2):
    total = 0
    for i in range (len(v1)):
        total = total + abs(v1[i]-v2[i])
    return total

def getMinkowski(v1,v2,p):
    total = 0
    for i in range (len(v1)):
        total = total + abs((v1[i]-v2[i])**p)
    return total ** (1/p)

class kNNClassifier:
    def __init__(self, n_neighbours=3, metric= "euclidean", p=2):
        self.n_neighbours = n_neighbours
        self.metric = metric
        self.p = p

    def fit(self,X,y):

        #saving training rows
        self.X_train = []
        for row in X:
            self.X_train.append(list(row))

        #saving training labels
        self.y_train = (list(y))

    def getNeighbours(self, test_row):
        #list containing distance to neighbours
        distances = [] 
        neighbours = []
        for i in range (len(self.X_train)):
            train_row = self.X_train[i]
            label = self.y_train[i]

            #obtaining distance from test row and training row based on selected metric
            if self.metric == "euclidean":
                distance = getEuclidean(train_row, test_row)

            elif self.metric == "manhattan":
                distance = getManhattan(train_row, test_row)

            elif self.metric == "minkowski":
                distance = getMinkowski(train_row, test_row, self.p)

            distances.append((distance,label, self.p))

        #sorts distances starting with shortest
        distances.sort()
        for i in range (self.n_neighbours):
            #appending only label to neighbours list
            neighbours.append(distances[i][1])

        return neighbours


    #determines corresponding letter based on distance to training data
    def predict(self,X):
        predictions = []
        for test_row in X:
            neighbours = self.getNeighbours(test_row)
            best_label = None
            best_score = -1

            for label in neighbours:
                count = neighbours.count(label)
                if count > best_score:
                    best_score = count
                    best_label = label
            predictions.append(best_label)

        return predictions

if __name__ == "__main__":
    print("Euclidean distance is", getEuclidean([0,0,0],[255,255,255]))
    print("Manhattan distance is", getManhattan([0,0,0],[255,255,255]))
    print("Minkowski distance is", getMinkowski([0,0,0],[255,255,255],3))


    #example training set and test data
    X_train = [(1,1), (1,2), (8,8), (9,9)]
    y_train = ["A","A","B","B"]
    X_test = [(1,1.5),(9,8.5)]


    knn = kNNClassifier(n_neighbours = 3, metric = "euclidean" )
    knn.fit(X_train, y_train)
    print(knn.predict(X_test))