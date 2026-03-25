class ModelDepth:
    def __init__(self, name):
        self.name = name
        
    def estimate_depth(self, image):
        # Aquí iría la lógica real para estimar la profundidad a partir de la imagen
        # Por ahora, solo devuelve un mensaje de ejemplo
        return f"Estimación de profundidad realizada con {self.name}"
    
    def get_infer_image(self, encoder: str, name: str, image_in: str, image_out=None, x=150, y=150):
        return f"Imagen inferida con {self.name}"