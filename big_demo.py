
import tkinter as tk
from PIL import Image, ImageDraw
import torch
import torchvision.transforms as transforms
import cv2
import numpy as np

import models

# === CONFIG ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 720

BRUSH_SIZE = 8

NUM_CLASSES = 27

# === LOAD MODEL ===
model = models.TestModel(NUM_CLASSES)
#model = models.MinimalModel(NUM_CLASSES)
#model = models.FCLModel(NUM_CLASSES)

checkpoint = torch.load(
    # -- OUR MODELS --
    "./models/ours/test/emnistv2/model.pth",
    #"./models/ours/minimals/minimalv7/model.pth",
    #"./models/ours/fcl/fclv2/model.pth",

    # -- ANALYSIS MDOELS --
    #"./models/analysis/test/emnistv2/model.pth",
    #"./models/analysis/minimals/minimalv7/model.pth",
    #"./models/analysis/fcl/model.pth",
    
    # -- NOTEBOOK MODELS --
    #"./models/new/test/model.pth",
    #"./models/new/minimals/model.pth",
    #"./models/new/fcl/model.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()


# === IMAGE PROCESSING ===
def preprocess_character(character):
    # Preserve aspect ratio and add margins
    h, w = character.shape

    scale = 20 / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    character = cv2.resize(character, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center on 28x28 black background
    result = np.zeros((28, 28), dtype=np.uint8)

    x = (28 - new_w) // 2
    y = (28 - new_h) // 2

    result[y:y+new_h, x:x+new_w] = character

    pil_image = Image.fromarray(result)
    pil_image = pil_image.transpose(Image.Transpose.TRANSPOSE)
    
    tensor = transforms.ToTensor()(pil_image)

    return tensor.unsqueeze(0).to(DEVICE)


# === CHARACTER DETECTION ===
def detect_characters(image):
    binary = (np.array(image) > 40).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    components = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area < 12:
            continue

        components.append([x, y, w, h])

    # Separate large components and small components
    heights = [c[3] for c in components]
    if not heights:
        return []

    median_height = np.median(heights)

    large = [c for c in components if c[3] >= median_height * 0.6]
    small = [c for c in components if c[3] < median_height * 0.6]

    # Merge small components into nearby large components
    for sx, sy, sw, sh in small:

        dot_center = sx + sw / 2

        candidates = [
            c for c in large
            if c[1] > sy and abs((c[0] + c[2] / 2) - dot_center) < c[2]
        ]
        if not candidates:
            continue

        target = min(candidates, key=lambda c: abs((c[0] + c[2] / 2) - dot_center))

        x, y, w, h = target

        x2 = max(x + w, sx + sw)
        y2 = max(y + h, sy + sh)

        target[0] = min(x, sx)
        target[1] = min(y, sy)
        target[2] = x2 - target[0]
        target[3] = y2 - target[1]

    # Extract final character images
    characters = []

    for x, y, w, h in large:
        characters.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "image": np.array(image)[y:y+h, x:x+w]
        })

    return sorted(characters, key=lambda c: c["x"])


# === PREDICTION ===
def recognize_characters(characters):
    results = []

    with torch.no_grad():
        for character in characters:
            tensor = preprocess_character(character["image"])

            output = model(tensor)

            probabilities = torch.softmax(output, dim=1)[0]
            probabilities[0] = 0

            confidence, prediction = probabilities.max(dim=0)

            index = prediction.item()

            letter = chr(ord("A") + index - 1)

            results.append({
                **character,
                "letter": letter,
                "confidence": confidence.item()
            })

    return results


# === TKINTER APP ===
root = tk.Tk()
root.title("Handwritten Character Recognition")
root.geometry("1300x870")

# Drawing for canvas
canvas = tk.Canvas(
    root,
    width=CANVAS_WIDTH,
    height=CANVAS_HEIGHT,
    bg="black",
    cursor="cross"
)
canvas.pack(pady=10)

# Drawing for image
image = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), 0)
draw = ImageDraw.Draw(image)

last_x = None
last_y = None


# === DRAWING ===
def start_draw(event):
    global last_x, last_y

    last_x = event.x
    last_y = event.y

def draw_character(event):
    global last_x, last_y

    if last_x is not None:
        # Draw on canvas
        canvas.create_line(
            last_x,
            last_y,
            event.x,
            event.y,
            fill="white",
            width=BRUSH_SIZE,
            capstyle=tk.ROUND,
            smooth=True
        )

        # Draw on PIL image
        draw.line(
            (last_x, last_y, event.x, event.y),
            fill=255,
            width=BRUSH_SIZE
        )
        
        r = BRUSH_SIZE // 2
        draw.ellipse(
            (event.x-r, event.y-r, 
             event.x+r, event.y+r),
            fill=255
        )

    last_x = event.x
    last_y = event.y

def stop_draw(event):
    global last_x, last_y

    last_x = None
    last_y = None


def clear_canvas():
    global image, draw

    canvas.delete("all")

    image = Image.new("L", (CANVAS_WIDTH, CANVAS_HEIGHT), 0)
    draw = ImageDraw.Draw(image)

    result_label.config(text="Draw some characters")


# === PREDICTION ===
def predict():
    canvas.delete("boxes")

    characters = detect_characters(image)
    if not characters:
        result_label.config(text="No characters detected")
        return

    results = recognize_characters(characters)

    recognized_text = ""

    for result in results:
        x = result["x"]
        y = result["y"]
        w = result["w"]
        h = result["h"]

        letter = result["letter"]
        confidence = result["confidence"]

        recognized_text += letter

        # Bounding box
        canvas.create_rectangle(
            x - 3,
            y - 3,
            x + w + 3,
            y + h + 3,
            outline="#00FF66",
            width=2,
            tags="boxes"
        )

        # Prediction above bounding box
        canvas.create_text(
            x + w // 2,
            max(10, y - 15),
            text=f"{letter} {confidence*100:.0f}%",
            fill="#00FF66",
            font=("Arial", 12, "bold"),
            tags="boxes"
        )

    result_label.config(text=f"Recognized text: {recognized_text}")


# === CONTROLS ===
canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw_character)
canvas.bind("<ButtonRelease-1>", stop_draw)

controls = tk.Frame(root)

controls.pack(pady=10)

tk.Button(
    controls,
    text="Predict",
    command=predict,
    width=15,
    height=2
).pack(side=tk.LEFT, padx=10)

tk.Button(
    controls,
    text="Clear",
    command=clear_canvas,
    width=15,
    height=2
).pack(side=tk.LEFT, padx=10)

result_label = tk.Label(
    root,
    text="Draw some characters",
    font=("Arial", 18, "bold")
)
result_label.pack(pady=10)

root.mainloop()
