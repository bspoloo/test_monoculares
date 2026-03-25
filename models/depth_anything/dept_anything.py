from models.depth_anything.depth_anything_v2.dpt import DepthAnythingV2 # Importar el modelo Depth Anything V2
import torch
import cv2
from functions.graphic_comparation import graphic_comparation
from classes.model_depth import ModelDepth

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu' 

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}

class DepthAnything(ModelDepth):
    def __init__(self):
        super().__init__("DepthAnything V2")

    def estimate_depth(self, image):
        return f"Estimación de profundidad realizada con {self.name}"
    
    def get_infer_image(self, encoder='vitl', name=None, image_in=None, image_out=None, x=150, y=150):

        model = DepthAnythingV2(**model_configs[encoder])
        model.load_state_dict(torch.load(f'models/depth_anything/checkpoints/depth_anything_v2_{encoder}.pth', map_location='cpu'))
        model = model.to(DEVICE).eval()

        if image_out is None:
            image_out = f"assets/results/depth_anything_v2_{encoder}_{name}.png"

        raw_img = cv2.imread(image_in)

        depth = model.infer_image(raw_img)

        h, w = depth.shape

        if 0 <= x < w and 0 <= y < h:
            print(f"Profundidad en ({x},{y}): {depth[y, x]}")
            print(f"Dimensiones de la imagen: {w}x{h}")
        else:
            print("Las coordenadas están fuera de la imagen")

        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_norm = depth_norm.astype("uint8")

        cv2.circle(depth_norm, (x,y), 6, (255,255,255), -1)

        cv2.imwrite(image_out, depth_norm)

        graphic_comparation(raw_img, depth_norm, name)