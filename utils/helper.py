import torchvision
import torchvision.transforms.functional as TF

IMG_SIZE = 224
gl_mean = [0.4441, 0.4431, 0.4013]
gl_std = [0.1898, 0.1837, 0.1954]

def test_transformer(img):
    # Resize
    img = TF.resize(img, (IMG_SIZE, IMG_SIZE)).convert("RGB")
    # Convert to tensor
    img = TF.to_tensor(img)
    # Normalize ONLY image
    img = TF.normalize(
        img,
        mean=gl_mean,
        std=gl_std
    )
    return img
