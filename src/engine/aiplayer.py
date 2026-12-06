import os
import sys
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
from src.core import game
import random
from timeit import default_timer as timer
import threading
import copy
import time
from multiprocessing import Process,Queue

class Bestmove():
    def __init__(self,gs1):
        global gs
        gs=gs1
        #gs=game.Gamestate()
        if len(gs.movelog)>25:
            self.isendgame=self.checkifendgame()
        else:
            self.isendgame=False
        
        
        if self.isendgame==True:
            self.depth=8
        else:
            self.depth=6
        

        global pawntable
        global knightstable
        global bishoptable
        global queenstable
        global kingstable
        global rookstable

         

        pawntable = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [5, 10, 10, -20, -20, 10, 10, 5],
            [5, -5, -10, 0, 0, -10, -5, 5],
            [0, 0, 0, 20, 20, 0, 0, 0],
            [5, 5, 10, 25, 25, 10, 5, 5],
            [10, 10, 20, 30, 30, 20, 10, 10],
            [50, 50, 50, 50, 50, 50, 50, 50],
            [0, 0, 0, 0, 0, 0, 0, 0]]
    
        knightstable = [
            [-50, -40, -30, -30, -30, -30, -40, -50],
            [-40, -20, 0, 5, 5, 0, -20, -40],
            [-30, 5, 10, 15, 15, 10, 5, -30],
            [-30, 0, 15, 20, 20, 15, 0, -30],
            [-30, 5, 15, 20, 20, 15, 5, -30],
            [-30, 0, 10, 15, 15, 10, 0, -30],
            [-40, -20, 0, 0, 0, 0, -20, -40],
            [-50, -40, -30, -30, -30, -30, -40, -50]]

        bishoptable = [
            [-20, -10, -10, -10, -10, -10, -10, -20],
            [-10, 5, 0, 0, 0, 0, 5, -10],
            [-10, 10, 10, 10, 10, 10, 10, -10],
            [-10, 0, 10, 10, 10, 10, 0, -10],
            [-10, 5, 5, 10, 10, 5, 5, -10],
            [-10, 0, 5, 10, 10, 5, 0, -10],
            [-10, 0, 0, 0, 0, 0, 0, -10],
            [-20, -10, -10, -10, -10, -10, -10, -20]]

        rookstable = [
            [0, 0, 0, 5, 5, 0, 0, 0],
            [-5, 0, 0, 0, 0, 0, 0, -5],
            [-5, 0, 0, 0, 0, 0, 0, -5],
            [-5, 0, 0, 0, 0, 0, 0, -5],
            [-5, 0, 0, 0, 0, 0, 0, -5],
            [-5, 0, 0, 0, 0, 0, 0, -5],
            [5, 8, 8, 8, 8, 8, 8, 5],
            [0, 0, 0, 0, 0, 0, 0, 0]]

        queenstable = [
            [-20, -10, -10, -5, -5, -10, -10, -20],
            [-10, 0, 0, 0, 0, 0, 0, -10],
            [-10, 5, 5, 5, 5, 5, 0, -10],
            [0, 0, 5, 5, 5, 5, 0, -5],
            [-5, 0, 5, 5, 5, 5, 0, -5],
            [-10, 0, 5, 5, 5, 5, 0, -10],
            [-10, 0, 0, 0, 0, 0, 0, -10],
            [1, 0, 0, -1, -2, -1, -1, 1]]
        
        if self.isendgame==True:
            kingstable = [
                [20, 20, 30, 0, 0, 0, 30, 20],
                [5, 5, 0, 0, 0, 0, 5, 5],
                [-10, -20, -20, -20, -20, -20, -20, -10],
                [-20, -30, -30, -40, -40, -30, -30, -20],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30],
                [-30, -40, -40, -50, -50, -40, -40, -30]]

        else:
            kingstable = [
               [-40,-30,0,0,0,0,-30,-40],
               [-30,-20,1,2,2,1,-20,-30],
               [-10,-5,1,2,2,1,-5,-10],
               [0,0,5,5,5,5,0,0],
               [0,0,5,5,5,5,0,0],
               [-10,-5,1,2,2,1,-5,-10],
               [-30,-20,1,2,2,1,-20,-30],
               [-40,-30,0,0,0,0,-30,-40]]
        
        self.bestmove=self.getbestmove()
        

        """if len(gs.movelog)<13:
            a=[0,1,1]
            b=random.choice(a)
            if b==0:
                self.bestmove=self.get_random_move()"""


    def get_eval(self):
        if gs.ischeckmate:
            if gs.whitetomove:
                eval= -100000
            else:
                eval= 100000

        elif gs.isstalemate:
            return -100
        elif gs.isdraw==True:
            return -100
        else:
            eval=self.materialvalue()

        if gs.whitetomove:
            return eval
                
        else:
            return -eval


        
    def materialvalue(self):
        
        score=0
        for i in range(len(gs.board)):
            a=7-i
            for r in range(len(gs.board[i])):

                if gs.board[i][r]=='p':
                    score =score+ 100 + pawntable[i][r]
                elif gs.board[i][r]=='P':
                    score =score- 100 -pawntable[a][r]

                elif gs.board[i][r]=='n':
                    score =score+ 300 + knightstable[i][r]
                elif gs.board[i][r]=='N':
                    score =score - 300-knightstable[a][r]
                
                elif gs.board[i][r]=='b':
                    score =score +330 + bishoptable[i][r]
                elif gs.board[i][r]=='B':
                    #tmp=self.knightstable
                    score = score- 330 - bishoptable[a][r]

                elif gs.board[i][r]=='q':
                    score=score+900+queenstable[i][r]
                elif gs.board[i][r]=='Q':
                    score=score-900-queenstable[a][r]

                elif gs.board[i][r]=='r':
                    score=score+500 + rookstable[i][r]
                elif gs.board[i][r]=='R':
                    score=score-500 - rookstable[a][r]
        return -score        
        

    def checkifendgame(self):
        pieces=0
        for i in range(len(gs.board)):
            for r in range(len(gs.board[i])):
                if gs.board[i][r]!='-' :
                    pieces+=1
        if pieces<9:
            return True
        else:
            return False


    def getbestmove(self):
        
        bestMove = None
        bestValue = -9999
        alpha = -10000
        beta = 10000
        for move in gs.getValidmoves():
            st=timer()  
            gs.makemove(move,human=True) 
            #print(gs.whitetomove,move.piecemoved,move.startrow,move.startcol,move.endrow,move.endcol)
            boardValue = -self.alphabeta(-beta, -alpha, self.depth - 1)
            #print(boardValue,gs.whitetomove,move.piecemoved)
            if boardValue > alpha:
                alpha=boardValue
                bestMove=move
            if alpha>=beta:
                return bestMove
            gs.undo(human=True)
            en=timer()
            #print((en-st))

        #print(boardValue,bestMove)
        return bestMove

    def alphabeta(self,alpha, beta, depthleft):
        #print(depthleft)
        bestscore = -9999
        if (depthleft == 0) or gs.isdraw==True or gs.isstalemate==True:
            #print(self.get_eval(),gs.whitetomove)
            return self.get_eval()
            #return quiesce(alpha, beta)
        else:
            for move in gs.getValidmoves():
                gs.makemove(move,human=True)
                score = -self.alphabeta(-beta, -alpha, depthleft - 1)
                #print(beta)
                #sprint(score,gs.whitetomove,move.piecemoved,move.startrow,move.startcol,move.endrow,move.endcol)
                gs.undo(human=True)
                if score > alpha:
                    alpha=score
                    bestscore=score
                if alpha>=beta:
                    return bestscore

        #print(bestscore)
        return bestscore


    def get_random_move(self):
        return random.choice(gs.getValidmoves())
