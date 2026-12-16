#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a Agent class for Task 2

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""

import math
import random

from a1_state import State


class MCTSNode:

    def __init__(self,state, moves, parent = None, move= None, my_turn = True, diff = 0):
        
        self.state = state
        self.parent = parent
        self.move = move 
        self.my_turn = my_turn
        self.diff = diff
        self.untried = list(moves)
        self.children = []
        self.visits = 0
        self.wins = 0.0

    def best_child(self, c= 1.4):
        return max(
            self.children,
            key= lambda n: n.wins / n.visits +
            c * math.sqrt(math.log(self.visits) / n.visits ))

class Agent:
    def __init__(self, name="B14"):
        self.name = name
        self.modes = ['minimax', 'alphabeta', 'mcts']
        self.depth = 3
        self.mcts_iterations = 450
        self.nodes = 0
    
    def __str__(self):
        return f"{self.name}, your mode is: {self.modes}"

    def next_move(self, state, mode = 'alphabeta'):
        if mode not in self.modes:
            raise ValueError("Unknown mode:" + mode)
        if mode == 'mcts':
            return self.mcts(state)
        best_letter, best_value = None, float('-inf')
        for letter, r, c in self.moves(state):
            gain, child= self.play(state, letter, r, c)
            value = gain + self.search(
                child,
                self.depth - 1,
                float('-inf'),
                float('inf'),
                False,
                mode == 'alphabeta'
            )
            if value > best_value:
                best_letter, best_value = letter , value
        return best_letter

    def search(self, state, depth, alpha, beta, maximising, prune):
        self.nodes += 1
        moves = self.moves(state)
        if depth == 0 or not moves: 
         return 0 
        best = float ('-inf') if maximising else float ('inf')
        for letter, r,c in moves:
            gain, child = self.play(state, letter, r, c)
            if maximising:
                value = gain + self.search(child, depth - 1, alpha, beta, False, prune)
                best = max(best, value)
                alpha = max(alpha, best)

            else:
                value = -gain + self.search(child, depth - 1, alpha, beta, True, prune)
                best = min(best, value)
                beta = min(beta, best)

            if prune and alpha >= beta:
                break
            
        return best

    def mcts(self, state):
        root_moves = self.moves(state)
        if not root_moves:
            return None
        root = MCTSNode (state, root_moves)

        for _ in range (self.mcts_iterations):
            node = root 
            while not node.untried and node.children:
                node = node.best_child()

            if node.untried:
                letter, r,c = node.untried.pop(random.randrange(len(node.untried)))
                gain, child_state = self.play(node.state,letter, r,c)
                diff = node.diff + (gain if node.my_turn else -gain)
                child = MCTSNode(child_state, self.moves(child_state), node, letter, not node.my_turn, diff)
                node.children.append(child)
                node = child
            final = self.rollout(node.state, node.my_turn, node.diff)
            result = 1 if final > 0 else 0.5 if final == 0 else 0
            while node is not None:
                 node.visits += 1
                 node.wins += result if not node.my_turn else 1 - result 
                 node = node.parent 

        return max(root.children, key = lambda n: n.visits).move

    def rollout(self, state, my_turn, diff):
        while True:
            moves = self.moves(state)
            if not moves:
                return diff
            letter, r, c = random.choice(moves)
            gain, state = self.play(state, letter, r,c)
            diff += gain if my_turn else -gain
            my_turn = not my_turn

    def moves(self, state):
        return [(chr(ord('A') + r * State.size + c), r, c)
            for r in range(State.size)
            for c in range(State.size)
            if state.grid[r][c] > 0]

    def play (self, state,letter, r ,c):
        child = State(state.grid)
        child.move(letter)
        cost = sum(1 for dr in(-1, 0, 1) for dc in (-1, 0, 1)
               if (dr or dc)
               and 0 <= r + dr < State.size and 0 <= c + dc < State.size
               and state.grid [r + dr][c + dc] > 0)
        bonus = 100 if child.numRegions() > state.numRegions () else 0
        return bonus - cost, child 

def tester():
    agent = Agent()
    print(agent)

    sa = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 1]])
            
    print("State sa:")
    print(sa)

    for modes in agent.modes:
        move = agent.next_move(sa,modes)
        print(modes, "chose:", move)
        assert State(sa.grid).move(move) is True
    print("Empty board:", agent.next_move(State(None)))

    line = State([
        [1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ])
    
    print("Hinger test:", agent.next_move(line))
    gain, child = agent.play(line, 'B', 0, 1)

    print("Gain:", gain)
    print("Original regions:", line.numRegions())
    print("New regions:", child.numRegions())

    gain, child = agent.play(line, 'A', 0, 0)

    print("Gain when removing A:", gain)
    print("Original regions:", line.numRegions())
    print("New regions:", child.numRegions())

if __name__ == "__main__":
    tester()



                                        


    


        