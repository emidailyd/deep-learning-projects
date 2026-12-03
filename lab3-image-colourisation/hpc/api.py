"""
Run: uvicorn api:app --host 0.0.0.0 --port 8000
"""

from io import BytesIO
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from PIL import Image
from torchvision import transforms

from model import ColorizationNet

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "colorization_model.pth"
OUT_DIR = BASE_DIR / "data" / "output"
IMAGE_SIZE = 256

OUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ColorizationNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

transform: Callable[[Image.Image], Tensor] = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

app = FastAPI(title="Image Colorization API")


def colorize_image(image: Image.Image) -> Image.Image:
    gray_image = image.convert("L")
    gray_tensor: Tensor = transform(gray_image)
    gray_tensor = gray_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        predicted_rgb = model(gray_tensor).squeeze(0).cpu()

    predicted_rgb = torch.clamp(predicted_rgb * 0.5 + 0.5, 0, 1)
    predicted_array = (predicted_rgb.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(predicted_array)


@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Image Colorization</title>
</head>
<body>
  <h2>Image Colorization</h2>
  <input id="file" type="file" accept="image/*">
  <button onclick="colorize()">Colorize</button>
  <p id="status"></p>

  <h3>Input</h3>
  <img id="input" width="256">

  <h3>Model result</h3>
  <img id="output" width="256">

  <script>
    async function colorize() {
      const file = document.getElementById("file").files[0];
      if (!file) return;

      document.getElementById("input").src = URL.createObjectURL(file);
      document.getElementById("status").textContent = "Processing...";

      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch("/colorize", { method: "POST", body: formData });
      const blob = await response.blob();

      document.getElementById("output").src = URL.createObjectURL(blob);
      document.getElementById("status").textContent = "Done";
    }
  </script>
</body>
</html>
"""


@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
        result = colorize_image(image)

        filename = file.filename or "uploaded_image.png"
        output_path = OUT_DIR / f"colorized_{Path(filename).stem}.png"
        result.save(output_path)

        buffer = BytesIO()
        result.save(buffer, format="PNG")
        buffer.seek(0)
        return StreamingResponse(buffer, media_type="image/png")
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))
