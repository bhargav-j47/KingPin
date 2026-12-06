import math

class Gamestate(): #gamestate class
    def __init__(self):
        self.fen='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0' #starting fen position 
        self.halfmoves=0
        self.halfmovelog=[]
        self.fullmoves=0
        self.castle_fen={'wks':'K','wqs':'Q','bks':'k','bqs':'q'}
        self.fenemp='-'
        self.fenmovelog=[]

        self.board=self.get_board() #chess board
        self.movelog=[]
        self.whitetomove=True #turn
        self.ischeckmate=False 
        self.isstalemate=False
        self.isdraw=False

        #keeping track of king and rook moves needed for castling
        self.wcastled=False
        self.bcastled=False
        self.wkingmoves=[]
        self.bkingmoves=[]
        self.wrookmoves=[]
        self.brookmoves=[]
        
        self.currentWkp=[7,4] #white kings current position
        self.currentBkp=[0,4] #black kings current position
        self.isincheck=self.ischeck() #is king in check

    #get board from staring fen
    def get_board(self):
        board=[]
        st=''
        
        for element in self.fen:
            if element.isdigit()==True:
                for i in range(int(element)):
                    st=st+'-'
            elif element==' ':
                break

            else:
                if element=='/':
                    board.append(list(st))
                    st=''
                else:
                    st=st+element
            
        board.append(list(st))
        return board

    #get fen from curren board position
    def getfen(self):
        st=''
        for i in range(len(self.board)):
            numbers=0
            for r in range(len(self.board[i])):
                if str(self.board[i][r])=='-':
                    numbers=numbers+1
                    if r==7 or numbers==8 :
                        st=st+str(numbers)
                        break
                else:
                    if numbers>0:
                        st=st+str(numbers)
                        numbers=0
                    else:
                        pass
                    st=st+str(self.board[i][r])
            if i<7:
                st=st+'/'
        st=st+' '
        if self.whitetomove==True:
            st=st+'w'
        else:
            st=st+'b'

        st=st+' ' 
        a=0
        if self.castle_fen['wks']=='K':
            st=st+'K'
            a +=1
        if self.castle_fen['wqs']=='Q':
            st=st+'Q'
            a +=1

        if self.castle_fen['bks']=='k':
            st=st+'k'
            a +=1
        if self.castle_fen['bqs']=='q':
            st=st+'q'
            a +=1
        if a==0:
            st=st+'-'

        st=st+' '
        st=st+str(self.fenemp)
        st=st+' '
        st=st+str(self.halfmoves)
        st=st+' '
        st=st+str(math.floor(self.fullmoves/2))

        self.fen=st 
        
    
    #all valid moves ( possible moves - invalid moves)
    def getValidmoves(self):
        self.validmoves=[]

        for mv in self.getPossiblemoves():
            self.makemove(mv)
            self.whitetomove=not self.whitetomove
            isincheck =self.ischeck()
            self.whitetomove=not self.whitetomove
            self.undo()
            
            if isincheck==True:
                pass
            else:
                self.validmoves.append(mv)


        if self.whitetomove==True:
            tmpck,tmpcq=self.castlemove(self.currentWkp[0],self.currentWkp[1],self.validmoves)
            if tmpck!=None:
                self.cm.append(tmpck)
            if tmpcq!=None:
                self.cm.append(tmpcq)

        if self.whitetomove==False:
            tmpck,tmpcq=self.castlemove(self.currentBkp[0],self.currentBkp[1],self.validmoves)
            
            if tmpck!=None:
                self.cm.append(tmpck)
            if tmpcq!=None:
                self.cm.append(tmpcq)
        
        if len(self.validmoves)==0 and self.isincheck==True:
            self.ischeckmate=True
        elif len(self.validmoves)==0 and self.isincheck==None:
            self.isstalemate=True
        else:
            self.isdraw=self.isdrawn()


        return self.validmoves
    
    #all possible moves
    def getPossiblemoves(self):
        moves=[]
        self.emp=[]
        self.cm=[]
        for i in range(len(self.board)):
            for r in range(len(self.board[i])):
                if self.whitetomove:
                    if self.board[i][r]=='P':
                        self.getpawnmoves(i,r,moves)
                        tmpe=self.empassantmove(i,r,moves)
                        if tmpe !=None:
                            self.emp.append(tmpe)      
                    elif self.board[i][r]=='R':
                        self.getrookmoves(i,r,moves)
                    elif self.board[i][r]=='N':
                        self.getknightmoves(i,r,moves)
                    elif self.board[i][r]=='B':
                        self.getbishopmoves(i,r,moves)
                    elif self.board[i][r]=='Q':
                        self.getqueenmoves(i,r,moves)
                    elif self.board[i][r]=='K':
                        self.getkingmoves(i,r,moves)
                        
                
                elif  self.whitetomove==False:
                    if self.board[i][r]=='p':
                        self.getpawnmoves(i,r,moves)
                        tmpe=self.empassantmove(i,r,moves)
                        if tmpe !=None:
                            self.emp.append(tmpe)
                    elif self.board[i][r]=='r':
                        self.getrookmoves(i,r,moves)
                    elif self.board[i][r]=='n':
                        self.getknightmoves(i,r,moves)
                    elif self.board[i][r]=='b':
                        self.getbishopmoves(i,r,moves)
                    elif self.board[i][r]=='q':
                        self.getqueenmoves(i,r,moves)
                    elif self.board[i][r]=='k':
                        self.getkingmoves(i,r,moves)
        return moves

    def getpawnmoves(self,i,r,moves):
        if self.whitetomove==True:
            if self.board[i-1][r]=='-':
                moves.append(Move((i,r),(i-1,r),self.board))
                if i==6 and self.board[i-2][r]=='-':
                    moves.append(Move((i,r),(i-2,r),self.board))
            if r-1 >=0:
                if str(self.board[i-1][r-1]).isupper()==False and self.board[i-1][r-1]!='-' :
                    moves.append(Move((i,r),(i-1,r-1),self.board))
            if r+1 <=7:
                if str(self.board[i-1][r+1]).isupper()==False and self.board[i-1][r+1]!='-':
                    moves.append(Move((i,r),(i-1,r+1),self.board))

        elif self.whitetomove==False:
            if self.board[i+1][r]=='-':
                moves.append(Move((i,r),(i+1,r),self.board))
                if i==1 and self.board[i+2][r]=='-':
                    moves.append(Move((i,r),(i+2,r),self.board))
            if r-1 >=0:
                if str(self.board[i+1][r-1]).isupper()==True and self.board[i+1][r-1]!='-':
                    moves.append(Move((i,r),(i+1,r-1),self.board))
            if r+1 <=7:
                if str(self.board[i+1][r+1]).isupper()==True and self.board[i+1][r+1]!='-':
                    moves.append(Move((i,r),(i+1,r+1),self.board))

    def getknightmoves(self,i,r,moves):
        knightmovedir=((2,-1),(2,1),(-2,-1),(-2,1),(1,-2),(1,2),(-1,-2),(-1,2))
        for m in knightmovedir:
            edr=i+m[0]
            edc=r+m[1]
            if 0<=edr<8 and 0<=edc<8:
                edp=self.board[edr][edc]
                if (str(edp)=='-') or (str(edp).isupper()==True and self.whitetomove==False) or (str(edp).isupper()==False and self.whitetomove==True):
                    moves.append(Move((i,r),(edr,edc),self.board))

    def getbishopmoves(self,i,r,moves):
        direction=[(-1,-1),(-1,1),(1,-1),(1,1)]
        for d in direction:
            for a in range(1,8):
                edr=i+d[0]*a
                edc=r+d[1]*a
                if 0<=edr<8 and 0<=edc<8:
                    edp=self.board[edr][edc]
                    if str(edp)=='-':
                        moves.append(Move((i,r),(edr,edc),self.board))
                    elif (str(edp).isupper()==False and self.whitetomove) or str(edp).isupper()==True and self.whitetomove==False:
                        moves.append(Move((i,r),(edr,edc),self.board))
                        break
                    else:
                        break

    def getrookmoves(self,i,r,moves):
        direction=[(-1,0),(0,-1),(1,0),(0,1)]
        for d in direction:
            for a in range(1,8):
                edr=i+d[0]*a
                edc=r+d[1]*a
                if 0<=edr<8 and 0<=edc<8:
                    edp=self.board[edr][edc]
                    if str(edp)=='-':
                        moves.append(Move((i,r),(edr,edc),self.board))
                    elif (str(edp).isupper()==False and self.whitetomove) or str(edp).isupper()==True and self.whitetomove==False:
                        moves.append(Move((i,r),(edr,edc),self.board))
                        break
                    else:
                        break

    def getqueenmoves(self,i,r,moves):
        self.getbishopmoves(i,r,moves)
        self.getrookmoves(i,r,moves)

    def getkingmoves(self,i,r,moves):
        kingmovesdir=((1,-1),(1,1),(1,0),(-1,0),(-1,-1),(-1,1),(0,-1),(0,1))
        for m in kingmovesdir:
            edr=i+m[0]
            edc=r+m[1]
            if 0<=edr<8 and 0<=edc<8:
                edp=self.board[edr][edc]
                if (str(edp)=='-'):
                    moves.append(Move((i,r),(edr,edc),self.board))

                elif str(edp).isupper() and self.whitetomove==False or str(edp).isupper()==False and self.whitetomove:
                    moves.append(Move((i,r),(edr,edc),self.board))

    def empassantmove(self,i,r,moves):
        empmove=None
        if len(self.movelog)>0:
            lastmove=self.movelog.pop()
            self.movelog.append(lastmove)

            if self.whitetomove==True and i==3:
                if lastmove.piecemoved=='p':
                    if lastmove.startrow == 1 and lastmove.endrow==3:
                        if lastmove.endcol == r+1 or lastmove.endcol==r-1:
                            empmove=Move((i,r),(i-1,lastmove.endcol),self.board,isempassant=True)
                            moves.append(empmove)
                            return empmove

                    else:
                        pass
                else:
                    pass

            if self.whitetomove==False and i==4:
                if lastmove.piecemoved=='P':
                    if lastmove.startrow == 6 and lastmove.endrow==4:
                        if lastmove.endcol == r+1 or lastmove.endcol==r-1:
                            empmove=Move((i,r),(i+1,lastmove.endcol),self.board,True)
                            moves.append(empmove)
                            return empmove

                    else:
                        pass
                else:
                    pass

    def castlemove(self,i,r,moves):
        kcmove=None
        qcmove=None

        wks,wqs=self.iswhitecastling()
        bks,bqs=self.isblackcastling()
        if self.isincheck==True:
            return None,None
        elif self.whitetomove==True and self.isincheck==None:
            if wks==True:
                mv1=Move((i,r),(i,r+1),self.board)
                self.makemove(mv1)
                self.whitetomove=not self.whitetomove
                isincheck1 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove

                mv2=Move((i,r),(i,r+2),self.board)
                self.makemove(mv2)
                self.whitetomove=not self.whitetomove
                isincheck2 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove
                
                
                if isincheck1==None and isincheck2==None:
                    kcmove=Move((i,r),(i,r+2),self.board,iscastlemove=True)
                    moves.append(kcmove)
                    

            if wqs==True:
                mv1=Move((i,r),(i,r-1),self.board)
                self.makemove(mv1)
                self.whitetomove=not self.whitetomove
                isincheck1 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove

                mv2=Move((i,r),(i,r-2),self.board)
                self.makemove(mv2)
                self.whitetomove=not self.whitetomove
                isincheck2 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove
                
                if isincheck1==None and isincheck2==None:
                    qcmove=Move((i,r),(i,r-2),self.board,iscastlemove=True)
                    moves.append(qcmove)

            
            return kcmove,qcmove
                    

        elif self.whitetomove==False and self.isincheck==None:
            bks,bqs=self.isblackcastling()
            if bks==True:
                mv1=Move((i,r),(i,r+1),self.board)
                self.makemove(mv1)
                self.whitetomove=not self.whitetomove
                isincheck1 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove

                mv2=Move((i,r),(i,r+2),self.board)
                self.makemove(mv2)
                self.whitetomove=not self.whitetomove
                isincheck2 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove
                
                
                if isincheck1==None and isincheck2==None:
                    kcmove=Move((i,r),(i,r+2),self.board,iscastlemove=True)
                    moves.append(kcmove)
                    

            if bqs==True:
                mv1=Move((i,r),(i,r-1),self.board)
                self.makemove(mv1)
                self.whitetomove=not self.whitetomove
                isincheck1 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove

                mv2=Move((i,r),(i,r-2),self.board)
                self.makemove(mv2)
                self.whitetomove=not self.whitetomove
                isincheck2 =self.ischeck()
                self.undo()
                self.whitetomove=not self.whitetomove
                
                
                if isincheck1==None and isincheck2==None:
                    qcmove=Move((i,r),(i,r-2),self.board,iscastlemove=True)
                    moves.append(qcmove)

            return kcmove,qcmove

    def iswhitecastling(self):
        wks=False
        wqs=False

        wKrmoved=False
        wQrmoved=False

        kingside=''
        queenside=''

        if len(self.wrookmoves)==0:
            pass
        else:
            for move in self.wrookmoves:
                if move.startrow==7 and move.startcol==0:
                    wQrmoved=True
                if move.startrow==7 and move.startcol==7:
                    wKrmoved=True
                    
        if len(self.wkingmoves)==0:
            try:
                if self.board[self.currentWkp[0]][self.currentWkp[1]+1]=='-':
                    if self.board[self.currentWkp[0]][self.currentWkp[1]+2]=='-':
                        kingside='vacant'
            except:
                pass
        if len(self.wkingmoves)==0:
            try:
                if self.board[self.currentWkp[0]][self.currentWkp[1]-1]=='-' :
                    if self.board[self.currentWkp[0]][self.currentWkp[1]-2]=='-' :
                        if self.board[self.currentWkp[0]][self.currentWkp[1]-3]=='-':
                            queenside='vacant'
            except:
                pass

        if self.wcastled==True:
            self.castle_fen['wks']='-'
            self.castle_fen['wqs']='-'
            
        elif len(self.wkingmoves)!=0:
            self.castle_fen['wks']='-'
            self.castle_fen['wqs']='-'
            
        else:
            if wKrmoved==False:
                self.castle_fen['wks']='K'
                if kingside=='vacant':
                    wks=True
            else:
                self.castle_fen['wks']='-'
            
            if wQrmoved==False:
                self.castle_fen['wqs']='Q'
                if queenside=='vacant':
                    wqs=True
            else:
                self.castle_fen['wqs']='-'
        
        return wks,wqs

    def isblackcastling(self):
        bks=False
        bqs=False

        bKrmoved=False
        bQrmoved=False

        kingside=''
        queenside=''

        if len(self.brookmoves)==0:
            pass
        else:
            for move in self.brookmoves:
                if move.startrow==0 and move.startcol==0:
                    bQrmoved=True
                if move.startrow==0 and move.startcol==7:
                    bKrmoved=True
        if len(self.bkingmoves)==0:
            try:
                if self.board[self.currentBkp[0]][self.currentBkp[1]+1]=='-' :
                    if self.board[self.currentBkp[0]][self.currentBkp[1]+2]=='-':
                        kingside='vacant'
            except:
                pass

        if len(self.bkingmoves)==0:
            try:
                if self.board[self.currentBkp[0]][self.currentBkp[1]-1]=='-' :
                    if self.board[self.currentBkp[0]][self.currentBkp[1]-2]=='-' :
                        if self.board[self.currentBkp[0]][self.currentBkp[1]-3]=='-':
                            queenside='vacant'
            except:
                pass

        
        if self.bcastled==True:
            self.castle_fen['bks']='-'
            self.castle_fen['bqs']='-'
        elif len(self.bkingmoves)!=0:
            self.castle_fen['bks']='-'
            self.castle_fen['bqs']='-'
        else:
            if bKrmoved==False :
                self.castle_fen['bks']='k'
                if kingside=='vacant':
                    bks=True
            else:
                self.castle_fen['bks']='-'
            
            if bQrmoved==False:
                self.castle_fen['bqs']='q'
                if queenside=='vacant':
                    bqs=True
            else:
                self.castle_fen['bqs']='-'
            
        return bks,bqs

    def ischeck(self):
        if self.whitetomove :
            self.whitetomove=not self.whitetomove
            a=self.getPossiblemoves()
            self.whitetomove=not self.whitetomove
            self.getPossiblemoves()
            for move in a:
                if move.endrow==self.currentWkp[0] and move.endcol==self.currentWkp[1]:
                    return True
                    break

        else:
            self.whitetomove=not self.whitetomove
            a=self.getPossiblemoves()
            self.whitetomove=not self.whitetomove
            self.getPossiblemoves()
            for move in a:
                if move.endrow==self.currentBkp[0] and move.endcol==self.currentBkp[1]:
                    return True
                    break
    
    def isdrawn(self):
        if self.halfmoves>=60:
            return True
        lasttm=get_fen_pos(self.fenmovelog)
        pos=get_fen_pos(self.fen)
        i=0
        for t in lasttm:
            if t==pos:
                i=i+1
            if i==3:
                return True
        return False

        

        

        
        


    def makemove(self,move,human=False):
        
        if self.whitetomove:
            empr=1
            srookrow=7
        else:
            empr=-1
            srookrow=0

        if move.piecemoved != '-':
            self.board[move.startrow][move.startcol]='-'
            self.board[move.endrow][move.endcol]=move.piecemoved
            #print(self.board[move.endrow][move.endcol])

            if move.piecemoved =='P' or move.piecemoved=='p':
                tm=True
            else:
                tm=False

            if tm==True and human==True:
                self.halfmovelog.append(self.halfmoves)
                self.halfmoves=0
                #print(abs(move.endrow-move.startrow))
                if abs(move.endrow-move.startrow)==2 and human==True:
                    tmpr,tmpc=no_convert_to_file(move.endrow+empr,move.endcol)
                    self.fenemp=str(tmpc)+str(tmpr)
                    
                else:
                    self.fenemp='-'
                    

            elif move.piececaptured !='-' and human==True:
                self.halfmovelog.append(self.halfmoves)
                self.halfmoves=0
                self.fenemp='-'
                

            elif human==True:
                self.fenemp='-'
                self.halfmoves+=1


            if move.piecemoved=='P' and move.endrow==0:
                self.board[move.endrow][move.endcol]='Q'
            
            if move.piecemoved=='p' and move.endrow==7:
                self.board[move.endrow][move.endcol]='q'


            if move.isempassant==True:
                self.board[move.endrow+empr][move.endcol]='-'

            if move.iscastlemove==True:
                cdir=move.endcol-move.startcol
                if cdir==-2:
                    self.board[srookrow][0]='-'
                    if self.whitetomove:
                        self.board[srookrow][move.endcol+1]='R'
                        self.wcastled=True
                    else:
                        self.board[srookrow][move.endcol+1]='r'
                        self.bcastled=True

                elif cdir==2:
                    self.board[srookrow][7]='-'
                    if self.whitetomove:
                        self.board[srookrow][move.endcol-1]='R'
                        self.wcastled=True
                    else:
                        self.board[srookrow][move.endcol-1]='r'
                        self.bcastled=True

            if move.piecemoved == 'K':
                self.wkingmoves.append(move)
                self.currentWkp=[move.endrow,move.endcol]
                wks,wqs=self.iswhitecastling()
            if move.piecemoved == 'k':
                self.bkingmoves.append(move)
                self.currentBkp=[move.endrow,move.endcol]
                bks,bqs=self.isblackcastling()
            
            if move.piecemoved== 'R':
                self.wrookmoves.append(move)       
            if move.piecemoved == 'r':
                self.brookmoves.append(move)
                
            self.isincheck=self.ischeck()
            self.whitetomove=not self.whitetomove
            
            self.fullmoves+=1
            self.getfen()
            if human==True:
                self.fenmovelog.append(self.fen)
            self.movelog.append(move)
            

    def undo(self,human=False):

        if self.whitetomove:
            empr=1
            srookrow=0 #reverse for undomove
        else:
            empr=-1
            srookrow=7 #reversed for undomove

        if len(self.movelog)!=0:
            move=self.movelog.pop()
            self.fullmoves-=1
            self.board[move.startrow][move.startcol]=move.piecemoved
            self.board[move.endrow][move.endcol]=move.piececaptured

        
            tm=True if move.piecemoved =='P' or move.piecemoved=='p' else False
            if tm==True  and human==True:
                self.halfmoves=self.halfmovelog.pop()


            elif move.piececaptured !='-' and human==True:
                self.halfmoves=self.halfmovelog.pop()
            elif human==True:
                self.halfmoves -=1

            if move.isempassant==True:
                if empr==1:
                    self.board[move.endrow-empr][move.endcol]='P'
                else:
                    self.board[move.endrow-empr][move.endcol]='p'

            if move.piecemoved == 'K':
                self.wkingmoves.pop()
                self.currentWkp=[move.startrow,move.startcol]
            if move.piecemoved == 'k':
                self.bkingmoves.pop()
                self.currentBkp=[move.startrow,move.startcol]

            if move.piecemoved== 'R':
                self.wrookmoves.pop()
            if move.piecemoved == 'r':
                self.brookmoves.pop()
            
            if move.iscastlemove==True:
                cdir=move.endcol-move.startcol
                if cdir==-2:
                    self.board[srookrow][move.endcol+1]='-'
                    if self.whitetomove==False: #reverse for undo moves
                        self.board[srookrow][0]='R'
                        self.wcastled=False
                    else:
                        self.board[srookrow][0]='r'
                        self.bcastled=False

                elif cdir==2:
                    self.board[srookrow][move.endcol-1]='-'
                    if self.whitetomove==False: #reverse for undo moves
                        self.board[srookrow][7]='R'
                        self.wcastled=False
                    else:
                        self.board[srookrow][7]='r'
                        self.bcastled=False

            self.ischeckmate=False
            self.isstalemate=False
            self.whitetomove=not self.whitetomove
            self.isincheck=self.ischeck()
            if human==True:
                if len(self.fenmovelog)>1:
                    self.fenmovelog.pop()
                #print(self.fenmovelog)
                self.fen=self.fenmovelog.pop()
                self.fenmovelog.append(self.fen)
            else:
                self.getfen()
            

    

class Move():
    def __init__(self,startsq,endsq,board,isempassant=False,iscastlemove=False):
        self.startrow=startsq[0]
        self.startcol=startsq[1]
        self.endrow=endsq[0]
        self.endcol=endsq[1]
        self.isempassant=isempassant
        self.iscastlemove=iscastlemove

        self.moveinfo=''
        
        self.piecemoved=board[self.startrow][self.startcol]
        self.piececaptured=board[self.endrow][self.endcol]

        self.MoveID=self.startrow*1000+self.startcol*100+self.endrow*10+self.endcol
        self.UCIname=self.get_move_name()

    def get_move_name(self):
        srank,sfile=no_convert_to_file(self.startrow,self.startcol)
        erank,efile=no_convert_to_file(self.endrow,self.endcol)
        return sfile+str(srank)+efile+str(erank)


    def __eq__(self,other):
        if isinstance(other,Move):
            return self.MoveID==other.MoveID
        return False

def no_convert_to_file(rank,file):
    info={0:[8,'a'],1:[7,'b'],2:[6,'c'],3:[5,'d'],4:[4,'e'],5:[3,'f'],6:[2,'g'],7:[1,'h']}

    return info[rank][0],info[file][1]

    
def get_fen_pos(fens):  #getting only positions and turn from complete fen used to check draw by repetation
    positions=[]
    if type(fens)==str:
        pos,turn,castle,emp,hm,fm=fens.split(" ")
        return pos+" "+turn

    for fen in fens:
        pos,turn,castle,emp,hm,fm=fen.split(" ")
        positions.append(pos+" "+turn)
    return positions
        
