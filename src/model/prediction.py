"""WIP !!!"""

import torch
from torchvision import models, transforms
from PIL import Image

# --------------------------
# 1. Charger les classes
# --------------------------
classes = [
    "classe1", "classe2", "classe3", "classe4",
    "classe5", "classe6", "classe7", "classe8",
    "classe9", "classe10", "classe11", "classe12"
]

# --------------------------
# 2. Transformations
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------
# 3. Charger le modèle
# --------------------------
NUM_CLASSES = 12

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load("resnet18_12classes.pth", map_location="cpu"))
model.eval()

# --------------------------
# 4. Fonction de prédiction
# --------------------------
def predict_image(path):
    img = Image.open(path).convert("RGB")
    img_t = transform(img).unsqueeze(0)  # ajouter batch dimension

    with torch.no_grad():
        output = model(img_t)
        _, predicted = torch.max(output, 1)
    
    print("Classe prédite :", classes[predicted.item()])

# --------------------------
# 5. Tester avec une image
# --------------------------
predict_image("PATH")