#(Group name:B14, 100464097)

from a1_state import State
from a2_agent import Agent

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

    while any(1 in row for row in state.grid):

        if currentPlayer == 0:
            player = agentA
            playerName = nameA
            oppName = nameB
        else:
            player = agentB
            playerName = nameB
            oppName = nameA

        print(playerName, "s turn")
        print(state)

        if player is None:
            move = input("Enter your move A to Z: ")
        else:
            move = player.next_move(state)

        if not isinstance(move, str) or len(move) != 1:
            print("Wrong move!")
            return oppName, scoreB if currentPlayer == 0 else scoreA

        move = move.upper()

        if move == "Z":
            print(playerName, "played Z and loses!")
            return oppName, scoreB if currentPlayer == 0 else scoreA
        
        if move < "A" or move > "Y":
            print("Wrong move!")
            return oppName, scoreB if currentPlayer == 0 else scoreA






    print("Final scores:")
    print(nameA, ":", scoreA)
    print(nameB, ":", scoreB)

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

if __name__ == "__main__":
    tester()