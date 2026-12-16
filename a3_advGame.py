#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes the advanced game file for task 8

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""

import time
import pickle
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from a1_state import State
from a2_agent import Agent
from preprocessing import add_features

FOLDER = Path(__file__).parent

#the classifier and landmarker are loaded once and stay in memory during the game
with open(FOLDER / "kNN.pkl", "rb") as file:
    model = pickle.load(file)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(FOLDER / "hand_landmarker.task")),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1)
landmarker = vision.HandLandmarker.create_from_options(options)

def load_photo(filename):
    #Loads a photo from the Photos folder, returns None if it cannot be opened
    path = Path("Photos") / filename
    if not path.is_file():
        print("Could not find that photo")
        return None
    try:
        return mp.Image.create_from_file(str(path))
    except Exception as e:
        print("Could not open that photo:", e)
        return None

def recognise(image):
    #Returns the letter for the hand in the image, or None if no hand is found"""
    result = landmarker.detect(image)
    if not result.hand_landmarks:
        print("No hand found")
        return None
    values = []
    for point in result.hand_landmarks[0]:
        values.extend([point.x, point.y, point.z])
    #the model was trained on ord() values, so convert back to a letter
    label = model.predict([add_features(values)])[0]
    return chr(int(label))

def get_move():
    #Gets the human move from a stored test image, then asks them to confirm"""
    while True:
        filename = input("Photo filename (e.g. Ved/num_A/num_photo.jpg): ").strip()
        image = load_photo(filename)
        if image is None:
            continue
        letter = recognise(image)
        if letter is None:
            continue
        answer = input(f"Recognised {letter}. Play it? (y/n): ").strip().lower()
        if answer == "y":
            return letter

#Saves moves played to a file
def saveHistory(played):
    with open("moves_played.txt", "w") as file:
        file.write("".join(played))

#Plays a game with agentA and agentB, None means its a human player
def play(state, agentA, agentB):
    scoreA = 100
    scoreB = 100
    nameA = "Human A" if agentA is None else agentA.name
    nameB = "Human B" if agentB is None else agentB.name
    currentPlayer = 0

    #Moves made and time used by each player (index 0 is A and index 1 is B)
    moveCount = [0, 0]
    timeUsed = [0.0, 0.0]
    played = []

    #The game will only finish until all the counters have been removed
    while any(1 in row for row in state.grid):
        if currentPlayer == 0:
            player, playerName, oppName, oppScore = agentA, nameA, nameB, scoreB
        else:
            player, playerName, oppName, oppScore = agentB, nameB, nameA, scoreA

        print(playerName, "s turn")
        print(state)

        startTime = time.time()
        if player is None:
            move = get_move()
        else: 
            move = player.next_move(state)
            
        timeUsed[currentPlayer] += time.time() - startTime

        #If its an illegal move than the other player wins!
        if not isinstance(move, str) or len(move) != 1:
            print("Wrong move!")
            return oppName, oppScore

        move = move.upper()

        #If Z is played then it ends the game
        if move == "Z":
            print(playerName, "played Z and lost!")
            return oppName, oppScore

        #Only letters A-Y are the cells on the board
        if move < "A" or move > "Y":
            print("Wrong move!")
            return oppName, oppScore

        row, col = divmod(ord(move) - ord("A"), State.size)

        #Cost of the move is number of active cells around the chosen cell
        cost = 0
        for r in range(row - 1, row + 2):
            for c in range(col - 1, col + 2):
                if (r, c) != (row, col) and 0 <= r < State.size and 0 <= c < State.size:
                    if state.grid[r][c] > 0:
                        cost += 1

        regionsBefore = state.numRegions()

        #move() returns false if the cell is empty
        if not state.move(move):
            print("Wrong move!")
            return oppName, oppScore

        #Bonus 100 if the move had a hinger because it creates more active regions
        bonus = 100 if state.numRegions() > regionsBefore else 0

        if currentPlayer == 0:
            scoreA += bonus - cost
        else:
            scoreB += bonus - cost

        moveCount[currentPlayer] += 1
        played.append(move)
        saveHistory(played)
        print(playerName, "has made", moveCount[currentPlayer], "moves and used", round(timeUsed[currentPlayer], 1), "seconds")

        currentPlayer = 1 - currentPlayer

    #When all counters are gone then the higher score wins
    print("Final scores:")
    print(nameA, ":", scoreA)
    print(nameB, ":", scoreB)
    print("Moves made:", nameA, moveCount[0], "-", nameB, moveCount[1])
    print("Time used:", nameA, round(timeUsed[0], 1), "seconds -", nameB, round(timeUsed[1], 1), "seconds")

    if scoreA > scoreB:
        print(nameA, "wins!")
        return nameA, scoreA
    if scoreB > scoreA:
        print(nameB, "wins!")
        return nameB, scoreB
    print("The game is a draw!")
    return None

#Play against the agent
def playYourself():
    state = State([
        [1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0]
    ])
    print("Result:", play(state, None, Agent("Computer")))

if __name__ == "__main__":
    playYourself()