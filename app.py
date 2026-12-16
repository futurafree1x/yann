"""
Draw a digit with the mouse and watch the network guess it

press C to clear

 Run with:  python app.py
"""

import json

import pygame

import nn

# --- load the trained network ---
with open("parameters.json") as f:
    params = json.load(f)


def forward(image):
    hidden = nn.layer(params["w1"], image, params["b1"])
    scores = nn.scores_layer(params["w2"], hidden, params["b2"])
    return nn.softmax(scores)


CELL = 20                 
PAD = 28 * CELL           
SIDE = 340               

CAT_IDLE = "cat/idle.jpg"           
CAT_THINKING = "cat/thinking.jpg"   
CAT_ANSWER = "cat/answer.jpg"       

image = [0.0] * 784

BRUSH = [(0, 0, 1.0),                                        
         (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),   
         (-1, -1, 0.5), (-1, 1, 0.5), (1, -1, 0.5), (1, 1, 0.5)]  


def paint(row, col):
    for dr, dc, amount in BRUSH:
        r, c = row + dr, col + dc
        if 0 <= r < 28 and 0 <= c < 28:
            i = r * 28 + c
            image[i] = max(image[i], amount)


def paint_line(start, end):
    (x0, y0), (x1, y1) = start, end
    steps = max(abs(x1 - x0), abs(y1 - y0)) // 5 + 1
    for s in range(steps + 1):
        x = x0 + (x1 - x0) * s / steps
        y = y0 + (y1 - y0) * s / steps
        if 0 <= x < PAD and 0 <= y < PAD:
            paint(int(y) // CELL, int(x) // CELL)


def fit(image):
    rows = [r for r in range(28) if any(image[r * 28 + c] > 0 for c in range(28))]
    cols = [c for c in range(28) if any(image[r * 28 + c] > 0 for r in range(28))]
    top, left = rows[0], cols[0]                       
    h, w = rows[-1] - top + 1, cols[-1] - left + 1

    scale = 20 / max(h, w)                            
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    off_y, off_x = (28 - new_h) // 2, (28 - new_w) // 2

    fitted = [0.0] * 784
    for y in range(new_h):
        for x in range(new_w):
            total = 0
            for sy in (0.25, 0.5, 0.75):
                for sx in (0.25, 0.5, 0.75):
                    r = top + int((y + sy) / scale)
                    c = left + int((x + sx) / scale)
                    total += image[r * 28 + c]
            fitted[(off_y + y) * 28 + off_x + x] = total / 9
    return fitted


def centre(image):
    total = sum(image)
    cy = sum((i // 28) * v for i, v in enumerate(image)) / total   
    cx = sum((i % 28) * v for i, v in enumerate(image)) / total    
    dy, dx = round(13.5 - cy), round(13.5 - cx)                    
    shifted = [0.0] * 784
    for i, v in enumerate(image):
        r, c = i // 28 + dy, i % 28 + dx
        if 0 <= r < 28 and 0 <= c < 28:
            shifted[r * 28 + c] = v
    return shifted


def guess():
    
    probs = forward(centre(fit(image)))         
    return probs.index(max(probs))


def wrap(text, font, width):
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if font.size(test)[0] <= width:
            line = test
        else:
            lines.append(line)
            line = word
    return lines + [line]


def draw_speech(surface, text, font, box):
    bx, by, bw, bh = box
    pygame.draw.rect(surface, (255, 255, 255), box, border_radius=20)
    pygame.draw.polygon(surface, (255, 255, 255),
                        [(bx + bw // 2 - 15, by + bh), (bx + bw // 2 + 15, by + bh), (bx + bw // 2, by + bh + 25)])
    lines = wrap(text, font, bw - 30)
    top = by + (bh - len(lines) * font.get_linesize()) // 2
    for i, line in enumerate(lines):
        label = font.render(line, True, (30, 30, 30))
        surface.blit(label, (bx + (bw - label.get_width()) // 2, top + i * font.get_linesize()))


# --- the window ---
pygame.init()
screen = pygame.display.set_mode((PAD + SIDE, PAD))
pygame.display.set_caption("cat guesses digit")
font = pygame.font.SysFont(None, 40)
clock = pygame.time.Clock()

def load_cat(path):
    picture = pygame.image.load(path).convert_alpha()
    scale = min((SIDE - 40) / picture.get_width(), 320 / picture.get_height())
    size = (int(picture.get_width() * scale), int(picture.get_height() * scale))
    return pygame.transform.smoothscale(picture, size)


cats = {"idle": load_cat(CAT_IDLE),
        "thinking": load_cat(CAT_THINKING),
        "answer": load_cat(CAT_ANSWER)}

drawing = False
last = None
state = "idle"                
text = "draw a digit"
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            drawing = True
            state, text = "thinking", "hmm..."
            last = event.pos
            paint_line(last, last)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drawing:
            drawing = False
            if max(image) > 0:        
                state, text = "answer", f"this digit is {guess()}"
            else:                     
                state, text = "idle", "draw a digit"
        elif event.type == pygame.MOUSEMOTION and drawing:
            paint_line(last, event.pos)
            last = event.pos
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            image[:] = [0.0] * 784    
            state, text = "idle", "draw a digit"

    for i, value in enumerate(image):
        shade = int(value * 255)
        row, col = divmod(i, 28)
        pygame.draw.rect(screen, (shade, shade, shade), (col * CELL, row * CELL, CELL, CELL))

    pygame.draw.rect(screen, (60, 60, 60), (4 * CELL, 4 * CELL, 20 * CELL, 20 * CELL), 1)

    pygame.draw.rect(screen, (35, 35, 45), (PAD, 0, SIDE, PAD))
    draw_speech(screen, text, font, (PAD + 25, 40, SIDE - 50, 130))
    cat = cats[state]
    screen.blit(cat, (PAD + (SIDE - cat.get_width()) // 2, 210))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()