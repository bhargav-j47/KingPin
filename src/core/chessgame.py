import argparse
import os
import sys
import pygame as pg
import time as t
from timeit import default_timer as timer
import copy

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.core import game
from src.core.game import Gamestate
from src.engine.aiplayer import Bestmove as AIPlayerBestmove
from src.engine.nnueai import getbestmove as nnue_getbestmove

# Opponent options: "aiplayer" or "nnueplayer"
OPPONENT = "nnueplayer"
# Human color options: "white" or "black"
HUMAN_COLOR = "white"
# Default max AI thinking time in seconds (for nnueplayer)
AI_TIME = 6.0


HEIGHT = WIDTH = 512
dimensions = 8
SQ_size=HEIGHT//dimensions
images={}
audio={}


def LoadImages(SQ_size):
    img_dir = os.path.join(_ROOT_DIR, 'assets', 'images')
    images['p']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Bp.png')),(SQ_size,SQ_size))
    images['n']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Bn.png')),(SQ_size,SQ_size))
    images['b']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Bb.png')),(SQ_size,SQ_size))
    images['r']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Br.png')),(SQ_size,SQ_size))
    images['q']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Bq.png')),(SQ_size,SQ_size))
    images['k']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Bk.png')),(SQ_size,SQ_size))
    images['P']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wp.png')),(SQ_size,SQ_size))
    images['N']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wn.png')),(SQ_size,SQ_size))
    images['B']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wb.png')),(SQ_size,SQ_size))
    images['R']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wr.png')),(SQ_size,SQ_size))
    images['Q']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wq.png')),(SQ_size,SQ_size))
    images['K']=pg.transform.scale(pg.image.load(os.path.join(img_dir, 'Wk.png')),(SQ_size,SQ_size))

def LoadAudio():
    aud_dir = os.path.join(_ROOT_DIR, 'assets', 'audio')
    audio['n']=pg.mixer.Sound(os.path.join(aud_dir, 'notify.mp3'))
    audio['m']=pg.mixer.Sound(os.path.join(aud_dir, 'move-self.mp3'))
    audio['c']=pg.mixer.Sound(os.path.join(aud_dir, 'capture.mp3'))

    pg.mixer.music.set_volume(0.5)

def drawboard(screen,SQ_size):
    colors=[pg.Color("white"),pg.Color("darkgreen")]
    for i in range(dimensions):
        for r in range(dimensions):
            color=colors[(i+r)%2]
            pg.draw.rect(screen,color,pg.Rect(r*SQ_size,i*SQ_size,SQ_size,SQ_size))

def _disp_coords(row, col, flip=False):
    return (7 - row, 7 - col) if flip else (row, col)


def drawPieces(screen,gs,SQ_size,flip=False):
    rank=0
    file=0
    for element in gs.fen:
        if element.isdigit()==False:
            if element=='/':
                rank=rank+1
                file=0
            elif element==' ':
                break
            else:
                dr, dc = _disp_coords(rank, file, flip)
                screen.blit(images[element],pg.Rect(dc*SQ_size,dr*SQ_size,SQ_size,SQ_size))
                file+=1
        elif element.isdigit()==True:
            file=file+int(element)

def highlight(screen,gs,sqselected,validmoves,SQ_size,flip=False,in_check=False):
    if len(gs.movelog) > 0:
        last_move = gs.movelog[-1]
        s_last = pg.Surface((SQ_size, SQ_size))
        s_last.set_alpha(130)
        s_last.fill((170, 210, 80))
        sr, sc = _disp_coords(last_move.startrow, last_move.startcol, flip)
        er, ec = _disp_coords(last_move.endrow, last_move.endcol, flip)
        screen.blit(s_last, (sc * SQ_size, sr * SQ_size))
        screen.blit(s_last, (ec * SQ_size, er * SQ_size))

    if len(sqselected) !=0:
        r,c=sqselected
        dr,dc=_disp_coords(r,c,flip)
        s=pg.Surface((SQ_size,SQ_size))
        s.set_alpha(120)
        s.fill(pg.Color("orange"))
        screen.blit(s,(dc*SQ_size,dr*SQ_size))   
        for move in validmoves:
            if move.startrow==r and move.startcol==c:
                s.fill(pg.Color("yellow"))
                s.set_alpha(100)
                mr, mc = _disp_coords(move.endrow, move.endcol, flip)
                screen.blit(s,(mc*SQ_size,mr*SQ_size))

    if in_check:
        s_chk=pg.Surface((SQ_size,SQ_size))
        s_chk.fill(pg.Color("red"))
        s_chk.set_alpha(150)
        if gs.whitetomove:
            kr, kc = _disp_coords(gs.currentWkp[0], gs.currentWkp[1], flip)
        else:
            kr, kc = _disp_coords(gs.currentBkp[0], gs.currentBkp[1], flip)
        screen.blit(s_chk,(kc*SQ_size,kr*SQ_size))

def drawText(screen,text):
    font = pg.font.SysFont('Comic Sans MS', 30,True,False)
    textmsg = font.render(str(text), 0, pg.Color('Black'))   
    textloc=pg.Rect(0,0,HEIGHT,WIDTH).move(WIDTH/2-textmsg.get_width()/2,HEIGHT/2-textmsg.get_height()/2)
    screen.blit(textmsg,textloc)
    


def drawgamestate(screen,gs,sqselected,validmoves,SQ_size,flip=False,in_check=False):
    drawboard(screen,SQ_size)
    highlight(screen,gs,sqselected,validmoves,SQ_size,flip,in_check)
    drawPieces(screen,gs,SQ_size,flip)


def show_start_menu(screen, default_opponent, default_color, default_time):
    """One-time pre-game menu to choose human color, AI opponent, and max AI thinking time."""
    pg.display.set_caption("Chess - Game Setup")
    title_font = pg.font.SysFont('Arial', 32, True)
    label_font = pg.font.SysFont('Arial', 20, True)
    btn_font = pg.font.SysFont('Arial', 18, True)

    selected_color = default_color
    selected_opp = default_opponent
    selected_time = default_time

    btn_white = pg.Rect(106, 130, 140, 42)
    btn_black = pg.Rect(266, 130, 140, 42)
    btn_nnue = pg.Rect(106, 220, 140, 42)
    btn_ai = pg.Rect(266, 220, 140, 42)

    time_options = [2.0, 4.0, 6.0, 10.0]
    time_btns = [(t_val, pg.Rect(86 + idx * 90, 310, 76, 42)) for idx, t_val in enumerate(time_options)]

    btn_start = pg.Rect(156, 395, 200, 50)

    clock = pg.time.Clock()
    while True:
        for e in pg.event.get():
            if e.type == pg.QUIT:
                return None, None, None
            elif e.type == pg.KEYDOWN and e.key in (pg.K_RETURN, pg.K_SPACE):
                return selected_opp, selected_color, selected_time
            elif e.type == pg.MOUSEBUTTONDOWN:
                pos = pg.mouse.get_pos()
                if btn_white.collidepoint(pos):
                    selected_color = "white"
                elif btn_black.collidepoint(pos):
                    selected_color = "black"
                elif btn_nnue.collidepoint(pos):
                    selected_opp = "nnueplayer"
                elif btn_ai.collidepoint(pos):
                    selected_opp = "aiplayer"
                elif btn_start.collidepoint(pos):
                    return selected_opp, selected_color, selected_time
                else:
                    for t_val, rect in time_btns:
                        if rect.collidepoint(pos):
                            selected_time = t_val
                            break

        screen.fill((34, 40, 49))
        title = title_font.render("Chess Setup", True, (240, 240, 240))
        screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 40))

        lbl1 = label_font.render("Play As:", True, (200, 205, 215))
        screen.blit(lbl1, (WIDTH // 2 - lbl1.get_width() // 2, 100))

        lbl2 = label_font.render("Opponent:", True, (200, 205, 215))
        screen.blit(lbl2, (WIDTH // 2 - lbl2.get_width() // 2, 190))

        lbl3 = label_font.render("Max AI Time (NNUE):", True, (200, 205, 215))
        screen.blit(lbl3, (WIDTH // 2 - lbl3.get_width() // 2, 280))

        def draw_btn(rect, text, active=False, primary=False):
            if primary:
                bg = (46, 160, 67)
                border = (110, 220, 130)
            elif active:
                bg = (56, 139, 253)
                border = (180, 215, 255)
            else:
                bg = (57, 65, 78)
                border = (100, 110, 125)
            pg.draw.rect(screen, bg, rect, border_radius=8)
            pg.draw.rect(screen, border, rect, width=2, border_radius=8)
            txt = btn_font.render(text, True, (255, 255, 255))
            screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

        draw_btn(btn_white, "White", active=(selected_color == "white"))
        draw_btn(btn_black, "Black", active=(selected_color == "black"))
        draw_btn(btn_nnue, "NNUE AI", active=(selected_opp == "nnueplayer"))
        draw_btn(btn_ai, "Classic AI", active=(selected_opp == "aiplayer"))
        for t_val, rect in time_btns:
            draw_btn(rect, f"{int(t_val)}s", active=(selected_time == t_val))
        draw_btn(btn_start, "Start Game", primary=True)

        pg.display.flip()
        clock.tick(30)
    

def main(opponent=OPPONENT, human_color=HUMAN_COLOR, ai_time=AI_TIME):
    pg.init()
    screen=pg.display.set_mode((HEIGHT,WIDTH)) 
    SQ_size=screen.get_height()//dimensions # here defined for pg.RESIZABLE
    opponent, human_color, ai_time = show_start_menu(screen, opponent, human_color, ai_time)
    if opponent is None:
        pg.quit()
        return

    flip = (human_color == "black")
    time_label = f" | {int(ai_time)}s" if opponent == "nnueplayer" else ""
    pg.display.set_caption(f"chess - Human: {human_color} | Opponent: {opponent}{time_label}")
    time=pg.time.Clock()
    white = [255, 255, 255]
    screen.fill(white)
    LoadImages(SQ_size)
    LoadAudio()
    running=True
    gs=Gamestate()
    in_check=(gs.ischeck()==True)
    validmoves=gs.getValidmoves()
    drawgamestate(screen,gs,(),validmoves,SQ_size,flip,in_check)
    pg.display.flip()
    ismovemade=False
    sqselected=()
    playerclicks=[]
    gameover=False
    playerone = (human_color == "white") #true if player is human
    playetwo = (human_color == "black")

    naud=0 #for playing c=notify audio only once
    #print(gs.board)

    
    while running:
        if gs.whitetomove==True and playerone==True:
            humanturn=True
        elif gs.whitetomove==False and playetwo==True:
            humanturn=True
        else:
            humanturn=False
        #print(humanturn)
        for e in pg.event.get():
            if e.type == pg.QUIT:
                running=False
            elif e.type==pg.KEYDOWN:
                if e.key==pg.K_z:
                    gs.undo(human=True)
                    print(gs.fen)
                    sqselected=()
                    playerclicks=[]
                    gameover=False
                    ismovemade=True
                elif e.key==pg.K_f:
                    print(gs.fen)
            elif  humanturn:
                if gameover==False and e.type==pg.MOUSEBUTTONDOWN  :
                    location=pg.mouse.get_pos()
                    col=location[0]//SQ_size
                    row=location[1]//SQ_size
                    row, col = _disp_coords(row, col, flip)
                    if sqselected==(row,col):
                        sqselected=()
                        playerclicks=[]
                    else:
                        sqselected=(row,col)
                        playerclicks.append(sqselected)

                
                    if len(playerclicks)==2:
                        move=game.Move(playerclicks[0],playerclicks[1],gs.board)
                        if move in validmoves:
                            move = validmoves[validmoves.index(move)]
                            gs.makemove(move,human=True)
                            #print(gs.fen)
                            print(move.UCIname)
                            ismovemade=True
                            sqselected=()
                            playerclicks=[]
                            if move.piececaptured !='-':
                                pg.mixer.Sound.play(audio['c'])
                            else:
                                pg.mixer.Sound.play(audio['m'])
                        else:
                            playerclicks=[sqselected]

        if gameover==False and humanturn==False:
                st=timer()
                if opponent == "nnueplayer":
                    move=nnue_getbestmove(copy.deepcopy(gs), time_limit=ai_time)
                else:
                    ai=AIPlayerBestmove(copy.deepcopy(gs))
                    move=ai.bestmove
                en=timer()
                print(f"[{opponent}] {en-st:.2f}s")
                sqselected=()
                
                cur_valid = gs.getValidmoves()
                if move in cur_valid:
                    move = cur_valid[cur_valid.index(move)]
                    gs.makemove(move,human=True)
                    gs.board=gs.get_board()
                    print(gs.fen)
                    ismovemade=True
                    if move.piececaptured !='-':
                        pg.mixer.Sound.play(audio['c'])
                    else:
                        pg.mixer.Sound.play(audio['m'])
                    
                       

        if ismovemade:
            in_check=(gs.ischeck()==True)
            validmoves=gs.getValidmoves()
            ismovemade=False
        
        SQ_size=screen.get_height()//dimensions 
        drawgamestate(screen,gs,sqselected,validmoves,SQ_size,flip,in_check)
        
         


        if gs.ischeckmate==True:
            if naud==0:
                pg.mixer.Sound.play(audio['n'])
                naud=1
                print(gs.fenmovelog)
            gameover=True
            if gs.whitetomove:
                drawText(screen,"Black wins by checkmate")
            else:
                drawText(screen,"White wins by checkmate")

        if gs.isstalemate==True:
            if naud==0:
                pg.mixer.Sound.play(audio['n'])
                naud=1
            gameover=True
            if gs.whitetomove:
                drawText(screen,"stalemate")
            else:
                drawText(screen,"stalemate")
        if gs.isdraw==True:
            if naud==0:
                pg.mixer.Sound.play(audio['n'])
                naud=1
            gameover=True
            drawText(screen,"game drawn")

        time.tick()
        pg.display.flip()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description="Play Chess against aiplayer or nnueplayer")
    parser.add_argument(
        "--opponent",
        choices=["aiplayer", "nnueplayer"],
        default=OPPONENT,
        help="Choose AI opponent (default: nnueplayer)",
    )
    parser.add_argument(
        "--color",
        choices=["white", "black"],
        default=HUMAN_COLOR,
        help="Choose human color: white or black (default: white)",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=AI_TIME,
        help="Max AI thinking time in seconds for nnueplayer (default: 6.0)",
    )
    args = parser.parse_args()
    main(opponent=args.opponent, human_color=args.color, ai_time=args.time)


