import base64, io, json, pathlib, random, textwrap
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFont, ImageOps

app = FastAPI()
RED = (210, 25, 35)
FONT = pathlib.Path(__file__).with_name("Caveat.ttf")

def load(data):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1400, 1900))
    return img

def jpeg(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()

def font(size):
    if FONT.exists():
        return ImageFont.truetype(str(FONT), size)
    return ImageFont.load_default(size=size)

def pen(draw, points, width):
    """A slightly shaky stroke, so it looks drawn by hand."""
    path = [points[0]]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        for i in range(1, 9):
            path.append((x1 + (x2 - x1) * i / 8 + random.uniform(-1.2, 1.2),
                         y1 + (y2 - y1) * i / 8 + random.uniform(-1.2, 1.2)))
    draw.line(path, fill=RED, width=width, joint="curve")

@app.post("/prepare")
async def prepare(file: UploadFile = File(...)):
    # The AI must see exactly the picture we draw on, so the boxes line up.
    return Response(jpeg(load(await file.read())), media_type="image/jpeg")

@app.post("/annotate")
async def annotate(file: UploadFile = File(...), marking: str = Form(...)):
    img, data = load(await file.read()), json.loads(marking)
    random.seed(7)
    W, H = img.size
    unit = max(W // 40, 14)
    margin, width = W // 3, max(W // 300, 2)
    body = font(int(unit * 1.5))
    chars = int((W + margin - 2 * unit) / (unit * 0.65))
    feedback = textwrap.wrap(data.get("feedback", ""), chars)
    line_h = int(unit * 1.7)
    out = Image.new("RGB", (W + margin, H + line_h * len(feedback) + 2 * unit), "white")
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)

    next_free = unit * 6  # keeps margin comments from overlapping
    for m in sorted(data.get("marks", []), key=lambda m: m.get("box", [0])[0]):
        box = m.get("box", [])
        if len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [max(0, min(1000, v)) for v in box]
        x1, x2 = sorted((xmin * W / 1000, xmax * W / 1000))
        y1, y2 = sorted((ymin * H / 1000, ymax * H / 1000))
        tx, ty = min(x2 + unit * 0.3, W - unit), (y1 + y2) / 2
        if m.get("correct"):
            pen(draw, [(tx, ty), (tx + unit * .5, ty + unit * .6),
                       (tx + unit * 1.6, ty - unit)], width + 1)
        else:
            step = unit * .6
            count = max(int((x2 - x1) / step), 2)
            pen(draw, [(x1 + (x2 - x1) * i / count, y2 + (4 if i % 2 else -1))
                       for i in range(count + 1)], width)
            pen(draw, [(tx, ty - unit * .6), (tx + unit, ty + unit * .6)], width + 1)
            pen(draw, [(tx + unit, ty - unit * .6), (tx, ty + unit * .6)], width + 1)
        note = textwrap.wrap(m.get("comment", ""), max(int(margin / (unit * 0.65)), 10))
        if note:
            y = max(int(y1), next_free)
            for i, text in enumerate(note):
                draw.text((W + unit * .5, y + i * line_h), text, fill=RED, font=body)
            next_free = y + line_h * len(note) + unit // 2

    cx, cy = W + margin // 2, unit * 3
    draw.text((cx, cy), f"{data['score']}/{data['max_score']}", fill=RED,
              font=font(unit * 3), anchor="mm")
    draw.ellipse((cx - unit * 3.3, cy - unit * 2.2, cx + unit * 3.3, cy + unit * 2.2),
                 outline=RED, width=width + 1)
    for i, text in enumerate(feedback):
        draw.text((unit, H + unit + i * line_h), text, fill=RED, font=body)
    return {"image_base64": base64.b64encode(jpeg(out)).decode()}
