import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from torchvision import transforms
import io
import uvicorn
from fastapi import APIRouter


app = FastAPI()

fashionmnist_router = APIRouter(prefix="/fashionmnist", tags=["FashionMNIST"])

class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CheckImage()
model.load_state_dict(torch.load("ml_models/model (2).pth", map_location=device))
model.to(device)
model.eval()

classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred_idx = torch.argmax(output, dim=1).item()

    label = classes[pred_idx]
    return {"prediction": f"Модель думает, что это цифра: {label}"}

if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8001)