import matplotlib.pyplot as plt
import cv2
import numpy as np

class DepthViewer:
    def __init__(self, raw_img, depth_map, title):
        self.raw_img = raw_img
        self.depth_map = depth_map
        self.title = title
        self.fig = None
        self.ax1 = None
        self.ax2 = None
        
    def onclick(self, event):
        """Evento que se ejecuta al hacer clic en cualquiera de las imágenes"""
        if event.inaxes == self.ax1:
            # Clic en la imagen original
            x, y = int(event.xdata), int(event.ydata)
            if 0 <= x < self.raw_img.shape[1] and 0 <= y < self.raw_img.shape[0]:
                # Obtener valor de profundidad en las mismas coordenadas
                depth_value = self.depth_map[y, x] if self.depth_map is not None else None
                print(f"\n Click en imagen ORIGINAL - Coordenadas: ({x}, {y})")
                print(f"   Valor de profundidad: {depth_value:.2f}" if depth_value is not None else "   No hay mapa de profundidad")
                
                # Marcar el punto en ambas imágenes
                self.marcar_punto(x, y, depth_value)
                
        elif event.inaxes == self.ax2:
            # Clic en el mapa de profundidad
            x, y = int(event.xdata), int(event.ydata)
            if 0 <= x < self.depth_map.shape[1] and 0 <= y < self.depth_map.shape[0]:
                depth_value = self.depth_map[y, x]
                print(f"\n Click en MAPA DE PROFUNDIDAD - Coordenadas: ({x}, {y})")
                print(f"   Valor de profundidad: {depth_value:.2f}")
                
                # Marcar el punto en ambas imágenes
                self.marcar_punto(x, y, depth_value)
    
    def marcar_punto(self, x, y, depth_value):
        """Marca un punto en ambas imágenes"""
        # Limpiar marcas anteriores
        for ax in [self.ax1, self.ax2]:
            for line in ax.lines:
                line.remove()
            for text in ax.texts:
                text.remove()
        
        # Marcar en imagen original
        self.ax1.scatter(x, y, c='red', s=100, marker='o', edgecolors='white', linewidths=2)
        self.ax1.text(x+5, y-5, f'({x},{y})', color='red', fontsize=8, 
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # Marcar en mapa de profundidad
        self.ax2.scatter(x, y, c='red', s=100, marker='o', edgecolors='white', linewidths=2)
        self.ax2.text(x+5, y-5, f'{depth_value:.1f}', color='red', fontsize=8,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        print(f"Profundidad en ({x},{y}): {depth_value:.2f}")
        # Actualizar la figura
        self.fig.canvas.draw_idle()
    
    def show(self):
        """Muestra la figura con los eventos habilitados"""
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # Mostrar imagen original
        self.ax1.imshow(cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2RGB))
        self.ax1.set_title(f"Imagen Original - {self.title}")
        self.ax1.axis("off")
        
        # Mostrar mapa de profundidad
        im = self.ax2.imshow(self.depth_map, cmap='plasma')  # 'plasma' es más colorido
        self.ax2.set_title(f"Mapa de Profundidad - {self.title}")
        self.ax2.axis("off")
        
        # Agregar barra de color
        plt.colorbar(im, ax=self.ax2, label='Profundidad', fraction=0.046, pad=0.04)
        
        # Conectar el evento de clic
        self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        
        # Agregar instrucciones
        self.fig.suptitle("Haz clic en cualquier imagen para ver coordenadas y profundidad", 
                         fontsize=10, style='italic')
        
        plt.tight_layout()
        plt.show()


def graphic_comparation(raw_img, depth, title):
    """
    Muestra comparación con interacción de clic para mostrar coordenadas y profundidad
    """
    viewer = DepthViewer(raw_img, depth, title)
    viewer.show()