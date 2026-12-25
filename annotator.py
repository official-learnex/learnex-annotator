"""pip install fastapi uvicorn python-multipart pillow opencv-python-headless
Run: uvicorn annotator:app --host 0.0.0.0 --port 8000"""
import asyncio, sys
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
import base64, io, json, textwrap
import cv2, numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFont, ImageOps

app = FastAPI()
MARGIN = 80

def load(data):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1600, 2200))
    return img

def find_lines(img):
    """Return (top, bottom) of each handwritten line. Same photo gives same result."""
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    # remove ruled notebook lines
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, img.width // 8), np.uint8))
    ink = cv2.subtract(ink, rules)
    rows = (ink > 0).sum(axis=1) > img.width * 0.005
    lines, start = [], None
    for y, has_ink in enumerate([*rows, False]):
        if has_ink and start is None:
            start = y
        elif not has_ink and start is not None:
            if y - start >= 10:
                lines.append((start, y))
            start = None
    return lines

def canvas(img, right=0, bottom=0):
    out = Image.new("RGB", (img.width + MARGIN + right, img.height + bottom), "white")
    out.paste(img, (MARGIN, 0))
    return out

def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()

@app.post("/prepare")
async def prepare(file: UploadFile = File(...)):
    img = load(await file.read())
    out = canvas(img)
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=28)
    for n, (top, bottom) in enumerate(find_lines(img), 1):
        draw.text((20, (top + bottom) // 2), str(n), fill="blue", font=font, anchor="lm")
    return Response(png(out), media_type="image/png")

@app.post("/annotate")
async def annotate(file: UploadFile = File(...), marking: str = Form(...)):
    img, data = load(await file.read()), json.loads(marking)
    lines = find_lines(img)
    font = ImageFont.load_default(size=24)
    notes = [f"Score: {data['score']}/{data['max_score']}"]
    for i, m in enumerate(data["marks"], 1):
        notes += textwrap.wrap(f"[{i}] {m['note']}", 90)
    out = canvas(img, right=110, bottom=34 * len(notes) + 30)
    draw = ImageDraw.Draw(out)
    for i, m in enumerate(data["marks"], 1):
        if not 1 <= m["line"] <= len(lines):
            continue  # unsure placement: note stays at the bottom only
        top, bottom = lines[m["line"] - 1]
        x, y = img.width + MARGIN + 15, (top + bottom) // 2
        color = "green" if m["correct"] else "red"
        if m["correct"]:
            draw.line([(x, y), (x + 10, y + 12), (x + 30, y - 14)], fill=color, width=5)
        else:
            draw.line([(x, y - 12), (x + 26, y + 12)], fill=color, width=5)
            draw.line([(x, y + 12), (x + 26, y - 12)], fill=color, width=5)
        draw.text((x + 40, y), f"[{i}]", fill=color, font=font, anchor="lm")
    for k, text in enumerate(notes):
        draw.text((20, img.height + 15 + 34 * k), text, fill="red", font=font)
    return {"image_base64": base64.b64encode(png(out)).decode()}
