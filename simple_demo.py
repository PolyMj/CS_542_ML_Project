
import tkinter as tk
from PIL import Image, ImageDraw
import torch
import torchvision.transforms as transforms

import models

# === CONFIG ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CANVAS_SIZE = 400
BRUSH_SIZE = 12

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
    
    # -- RUN MODELS --
    #"./models/new/test/model.pth",
    #"./models/new/minimal/model.pth",
    #"./models/new/fcl/model.pth",
        
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

# === TKINTER APP ===
root = tk.Tk()
root.title("Handwritten Single Character Recognition")
root.resizable(False, False)

# Drawing for canvas
canvas = tk.Canvas(
    root,
    width=CANVAS_SIZE,
    height=CANVAS_SIZE,
    bg="black",
    cursor="cross"
)
canvas.pack(padx=10, pady=10)

# Drawing for image
image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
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
            last_x, last_y,
            event.x, event.y,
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

    image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
    draw = ImageDraw.Draw(image)

    result_label.config(text="Draw a character")


# === PREDICTION ===
def predict():
    img = image.copy()

    # Crop to the actual handwriting
    bbox = img.getbbox()
    if bbox is None:
        result_label.config(text="Draw something first!")
        return

    img = img.crop(bbox)

    # Add margins and preserve aspect ratio
    img.thumbnail((20, 20))

    processed = Image.new("L", (28, 28), 0)

    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    processed.paste(img, (x, y))
    processed = processed.transpose(Image.Transpose.TRANSPOSE)
    # Convert to tensor
    x_tensor = transforms.ToTensor()(processed)
    x_tensor = x_tensor.unsqueeze(0).to(DEVICE)

    # Model prediction
    with torch.no_grad():
        output = model(x_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = probabilities.max(dim=1)

    # EMNIST Letters uses labels 1-26
    character = chr(ord('A') + prediction.item() - 1)

    result_label.config(text=f"Prediction: {character} "f"({confidence.item()*100:.2f}%)")


# === CONTROLS ===
canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw_character)
canvas.bind("<ButtonRelease-1>", stop_draw)

controls = tk.Frame(root)
controls.pack(pady=5)

tk.Button(
    controls,
    text="Predict",
    command=predict,
    width=12
).pack(side=tk.LEFT, padx=5)

tk.Button(
    controls,
    text="Clear",
    command=clear_canvas,
    width=12
).pack(side=tk.LEFT, padx=5)

result_label = tk.Label(
    root,
    text="Draw a character",
    font=("Arial", 18)
)
result_label.pack(pady=15)

root.mainloop()
