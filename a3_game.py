#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a Game class for Task 3

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""
import time
from a1_state import State
from a2_agent import Agent

#Saves moves played to a file
def saveHistory(played):
    file = open("moves_played.txt", "w")
    file.write("".join(played))
    file.close()

#Plays a game with agentA and agentB, None means its a human player
def play(state, agentA, agentB):
    scoreA = 100
    scoreB = 100

    if agentA is None:
        nameA = "Human A"
    else:
        nameA = agentA.name

    if agentB is None:
        nameB = "Human B"
    else:
        nameB = agentB.name

    currentPlayer = 0
    
    #Moves made and time used by each player (index 0 is A and index 1 is B)
    moveCount = [0, 0]
    timeUsed = [0.0, 0.0]

    #Every move played
    played = []

    #The game will only finish until all the counters have been removed
    while any(1 in row for row in state.grid):
        
        #Player A players if current player is 0 otherwise its B
        if currentPlayer == 0:
            player = agentA
            playerName = nameA
            oppName = nameB
            oppScore = scoreB
        else:
            player = agentB
            playerName = nameB
            oppName = nameA
            oppScore = scoreA

        print(playerName, "s turn")
        print(state)
        
        startTime = time.time()

        #Move from the human or agent
        if player is None:
            move = input("Enter your move A to Z: ").strip()
        else:
            move = player.next_move(state)
            
        timeUsed[currentPlayer] = timeUsed[currentPlayer] + (time.time() - startTime)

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

        #Row and column of the chosen cell
        row = (ord(move) - ord("A")) // State.size
        col = (ord(move) - ord("A")) % State.size

        #Cost of the move is number of active cells for the chosen cell
        cost = 0
        for r in range(row - 1, row + 2):
            for c in range(col - 1, col + 2):
                if (r, c) != (row, col):
                    if 0 <= r < State.size and 0 <= c < State.size:
                        if state.grid[r][c] > 0:
                            cost = cost + 1

        regionsBefore = state.numRegions()

        #move() returns false if the cell is empty
        if not state.move(move):
            print("Wrong move!")
            return oppName, oppScore
        
        #Bonus 100 if the move had a hinger because it creates more active regions
        bonus = 0
        if state.numRegions() > regionsBefore:
            bonus = 100
        
        #Updates the scores of current player
        if currentPlayer == 0:
            scoreA = scoreA + bonus - cost
        else:
            scoreB = scoreB + bonus - cost
            
        moveCount[currentPlayer] = moveCount[currentPlayer] + 1
        played.append(move)
        saveHistory(played)
        print(playerName, "has made", moveCount[currentPlayer], "moves and used", round(timeUsed[currentPlayer], 1), "seconds")
        
        #Opponents turn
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
    elif scoreB > scoreA:
        print(nameB, "wins!")
        return nameB, scoreB
    else:
        print("The game is a draw!")
        return None

def tester():

    #2 players play a game
    state = State([
        [1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ])

    agentA = Agent("Player A")
    agentB = Agent("Player B")

    result = play(state, agentA, agentB)

    print("Game result:", result)

    #The history file should hold one letter for each move played
    file = open("moves_played.txt")
    history = file.read()
    file.close()

    print("Move history:", history)
    assert len(history) == 2

    #Play against the agent
    answer = input("Do you want to play a game? (y/n): ").strip().lower()

    if answer == "y":
        playYourself()

#Play against the agent
def playYourself():
    state = State([
        [1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0]
    ])

    result = play(state, None, Agent("Computer"))

    print("Result:", result)

#Compares the three agent modes on one board
def compareModes():
    state = State([
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1]
    ])
    agent = Agent("Compare")

    for mode in ["minimax", "alphabeta", "mcts"]:
        agent.nodes = 0
        startTime = time.time()
        move = agent.next_move(state, mode)
        timeTaken = time.time() - startTime

        print(mode, "chose", move, "| nodes:", agent.nodes, "| time:", round(timeTaken, 3), "seconds")

if __name__ == "__main__":
    tester()
    compareModes()