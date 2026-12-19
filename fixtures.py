"""Procedural, offline search fixtures. No benchmark photos or fonts required."""
import cv2
import numpy as np


def ink(hex_code):
    return tuple(bytes.fromhex(hex_code)[::-1])


PAPER = ink("fff6dc")
NAVY = ink("182d3a")
PEACH = ink("ffca83")
LABELS = ["ALTO", "TIDE", "ORBIT", "GROVE", "DUNE", "REEF"]
COLORS = ["e95935", "138b8c", "35487a", "386652", "e95935", "138b8c"]
CAPTIONS = ["LAKE DISTRICT", "HARBOUR LIGHT", "DEEP SKY", "FIELD NOTES", "SOUTH RIDGE", "ISLANDS"]


def poster(kind):
    bg = ink(COLORS[kind])
    img = np.full((360, 264, 3), PAPER, np.uint8)

    def rect(a, b, c, d, color):
        cv2.rectangle(img, (a,b), (c,d), color, -1)

    def dot(x, y, r, color):
        cv2.circle(img, (x,y), r, color, -1, cv2.LINE_AA)

    def poly(points, color):
        cv2.fillPoly(img, [np.int32(points)], color, cv2.LINE_AA)

    def label(word, x, y, size, color, weight=1):
        cv2.putText(img, word, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    rect(12, 12, 251, 295, bg)
    if kind == 0:
        dot(175, 136, 54, PEACH)
        poly([(12,228),(95,118),(150,203),(190,166),(251,240),(251,295),(12,295)], NAVY)
        poly([(66,156),(95,118),(119,155),(98,146),(89,155),(86,144)], PAPER)
        for i in range(8):
            x, y = 28 + (i*37)%52, 222 + 9*i
            rect(x, y, 235-i%3*28, y+2, PEACH if i%2 else bg)
    elif kind == 1:
        dot(75, 148, 42, PEACH)
        poly([(156,120),(183,120),(205,264),(135,264)], PAPER)
        rect(148,118,191,126,NAVY)
        rect(156,97,183,118,NAVY)
        rect(162,102,177,116,PEACH)
        poly([(145,97),(169,81),(194,97)], NAVY)
        for i in range(3):
            y=141+i*34
            rect(154-i*5,y,185+i*5,y+13,ink("df5433"))
        poly([(12,260),(185,233),(251,248),(251,295),(12,295)], NAVY)
        for i in range(12):
            x = 22 + (i*27)%190
            y = 267 + (i*13)%24
            rect(x,y,x+26,y+1,PAPER)
    elif kind == 2:
        rng = np.random.default_rng(7)
        for x,y in rng.integers((22,86),(242,284),(43,2)):
            dot(x,y,1+(x%2),PAPER)
        dot(131,190,67,PEACH)
        dot(151,173,49,ink("ea724b"))
        for r in (105,112):
            cv2.ellipse(img, (131,190), (r,22), -27, 0, 200, PAPER, 3, cv2.LINE_AA)
        dot(201,97,11,PAPER)
    elif kind == 3:
        dot(131,166,72,PEACH)
        for x,y,size in [(81,93,83),(186,132,66),(129,162,60)]:
            for k in range(4):
                h = y+k*int(.4*size)
                w = int(.24*size + k*7)
                poly([(x-w,h+int(.75*size)),(x,h),(x+w,h+int(.75*size))], NAVY)
            rect(x-3,y+size,x+3,293,NAVY)
        rect(12,281,251,295,NAVY)
    elif kind == 4:
        dot(132,173,71,PEACH)
        for i in range(6):
            y=208+15*i
            poly([(12,y),(65,y-25),(217,y+6),(251,y-8),(251,295),(12,295)], NAVY if i%2==0 else bg)
    else:
        for x,y,r in [(72,201,47),(175,136,52),(183,245,32)]:
            dot(x,y,r,PAPER)
            dot(x,y,r-6,NAVY)
            dot(x,y,r-16,PEACH)
    title = LABELS[kind]
    size = 1.76 if len(title)==4 else 1.52
    label(title, 24, 68, size, PAPER, 4)
    label(CAPTIONS[kind], 14, 331, .49, NAVY, 1)
    label('0'+str(kind+1), 204, 336, .95, NAVY, 2)
    for i in range(4):
        rect(17, 340+i*2, 62+i*27, 340+i*2, bg)
    return img


def place(canvas, sheet, cx, cy, height, angle):
    h,w = sheet.shape[:2]
    m = cv2.getRotationMatrix2D((w/2, h/2), angle, height/h)
    m[:, 2] += (cx-w/2, cy-h/2)
    size = (canvas.shape[1], canvas.shape[0])
    mask = np.full((h,w),255,np.uint8)
    shadow = m.copy()
    shadow[:,2] += (5,8)
    alpha = cv2.GaussianBlur(cv2.warpAffine(mask, shadow, size), (23,23), 6)
    canvas[:] = canvas * (1. - .29*alpha[:,:,None]/255.)
    cv2.warpAffine(sheet, m, size, dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)


def samples():
    cards = [poster(i) for i in range(6)]
    layouts = [
        [(4,300,200,370,0)], [(1,318,198,314,-6)],
        [(0,155,197,238,10),(1,432,216,292,-9)],
        [(2,281,203,338,5)], [(0,335,194,280,-14)],
        [(5,293,198,365,0)], [(3,193,190,306,-6),(2,438,208,212,8)],
        [(4,182,193,297,6),(1,420,215,247,-10)],
        [(3,309,195,315,12)], [(0,185,222,196,-13),(2,391,166,230,11)],
        [(5,153,198,240,8),(4,415,197,300,-4)],
        [(1,183,202,252,-6),(0,405,201,259,10)]]
    desks = ["d2b29b", "cbd3ce", "dfcfb5", "a6b7cd", "c1b5ad", "c9d6c1"]
    gallery = []
    rng = np.random.default_rng(21)
    for i, pieces in enumerate(layouts):
        paper = np.full((400,600,3), ink(desks[i%len(desks)]), dtype=np.uint8)
        grain = rng.normal(0, 2., (400,600,1))
        paper[:] = np.clip(paper+grain, 0, 255)
        for idx, *pose in pieces:
            place(paper, cards[idx], *pose)
        gallery.append(paper)
    return cards[:4], gallery
