import numpy as np
from classes.model_depth import ModelDepth
import onnxruntime as ort # ONNX Runtime para ejecutar modelos ONNX
import numpy as np # NumPy para manipulación de arrays
import cv2 # OpenCV para procesamiento de imágenes
from typing import Tuple, Dict, List # Tipos de datos para anotaciones de funciones
from matplotlib import pyplot as plt
from functions.graphic_comparation import graphic_comparation

class Metric3d(ModelDepth):
    def __init__(self):
        super().__init__("Metric3d V2")

    def estimate_depth(self, image):
        return f"Estimación de profundidad realizada con {self.name}"
    
    # Función para preparar la imagen de entrada para el modelo ONNX

    def prepare_input(self,
        rgb_image: np.ndarray, input_size: Tuple[int, int]
    ) -> Tuple[Dict[str, np.ndarray], List[int]]: # La función devuelve un diccionario con la imagen preparada y una lista con la información de padding

        h, w = rgb_image.shape[:2]
        scale = min(input_size[0] / h, input_size[1] / w)
        rgb = cv2.resize(
            rgb_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR
        ) # Redimensionar la imagen manteniendo la relación de aspecto

        padding = [123.675, 116.28, 103.53]
        h, w = rgb.shape[:2]
        pad_h = input_size[0] - h
        pad_w = input_size[1] - w
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        rgb: np.ndarray = cv2.copyMakeBorder(
            rgb,
            pad_h_half,
            pad_h - pad_h_half,
            pad_w_half,
            pad_w - pad_w_half,
            cv2.BORDER_CONSTANT,
            value=padding,
        )
        pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

        # Preparar la imagen para el modelo ONNX: convertir a formato CHW (Canal, Alto, Ancho) y agregar una dimensión de lote
        onnx_input = {
            "image": np.ascontiguousarray(
                np.transpose(rgb, (2, 0, 1))[None], dtype=np.float32
            ),  # 1, 3, H, W
        }
        # Devolver la imagen preparada y la información de padding para su uso posterior en la post-procesamiento
        return onnx_input, pad_info
    
    def get_infer_image(self, encoder='models/metric3d/checkpoints/v2-S-ONNX/model.onnx', name=None, image_in=None, image_out=None, x=150, y=150):
        # Función para ejecutar la inferencia del modelo ONNX y procesar la imagen de salida
        B = 1
        if "vit" in encoder:
            input_size = (616, 1064)  # [H, W]
            dummy_image = np.zeros([B, 3, input_size[0], input_size[1]], dtype=np.float32)
        else:
            input_size = (544, 1216)  # [H, W]
            dummy_image = np.zeros([B, 3, input_size[0], input_size[1]], dtype=np.float32)

        providers = [
            (
                "CUDAExecutionProvider",
                {"cudnn_conv_use_max_workspace": "0", "device_id": str(0)},
            )
        ]

        ort_session = ort.InferenceSession(encoder, providers=providers)

        # Dummy run para verificar salida
        outputs = ort_session.run(None, {"pixel_values": dummy_image})
        print(f"Output shape del modelo: {outputs[0].shape}")

        ## ----------- INFERENCIA REAL -----------

        rgb_image = cv2.imread(image_in)[:, :, ::-1]  # BGR -> RGB
        original_shape = rgb_image.shape[:2]

        onnx_input, pad_info = self.prepare_input(rgb_image, input_size)

        outputs = ort_session.run(None, {"pixel_values": onnx_input["image"]})
        depth = outputs[0].squeeze()  # [H, W]

        # Quitar padding
        depth = depth[
            pad_info[0]: input_size[0] - pad_info[1],
            pad_info[2]: input_size[1] - pad_info[3],
        ]

        # Volver al tamaño original
        depth = cv2.resize(
            depth,
            (original_shape[1], original_shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

        h, w = depth.shape
        print(f"Dimensiones de la imagen: {w}x{h}")

        # ----------- MOSTRAR PROFUNDIDAD -----------

        if 0 <= x < w and 0 <= y < h:
            print(f"Profundidad en ({x},{y}): {depth[y,x]:.3f} metros")
        else:
            print("Las coordenadas están fuera de la imagen")

        # ----------- VISUALIZACIÓN -----------

        depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = depth_vis.astype(np.uint8)

        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        
        if image_out is None:
            image_out = f"assets/results/metric3d_v2_{name}.png"
    
        # marcar punto medido
        cv2.circle(depth_colored, (x,y), 6, (255,255,255), -1)

        cv2.imwrite(image_out, depth_colored)

        graphic_comparation(rgb_image, depth, name)