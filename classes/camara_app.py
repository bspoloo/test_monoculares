import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import threading
import os
from classes.model_depth import ModelDepth
from models.depth_anything.dept_anything import DepthAnything
from models.metric3d.metric3d import Metric3d
import datetime

class CamaraApp:
    def __init__(self, window):
        self.window = window
        window.title("Cámara Web con Tkinter")
        window.geometry("800x600")
        
        self.data_image = {
            "name": None,
            "image_in": None,
            "image_out": None,
        }

        self.models = ["DepthAnything V2", "Metric3d V2"]
        self.selected = tk.StringVar(value="Selecciona un modelo")
        
        self.model : ModelDepth = None
        # Variables para controlar la cámara
        self.camara = None
        self.camara_activa = False
        self.hilo_camara = None
        
        # Variable para seleccionar la cámara
        self.camara_index = tk.IntVar(value=0)
        
        # Crear la interfaz
        self.crear_interfaz()
        
        # Detectar cámaras disponibles
        self.detectar_camaras()
    
    def crear_interfaz(self):
        # Frame principal
        frame_principal = ttk.Frame(self.window, padding="10")
        frame_principal.pack(fill=tk.BOTH, expand=True)
        
        # Frame para el video (izquierda)
        frame_video = ttk.LabelFrame(frame_principal, text="Vista de la cámara", padding="5")
        frame_video.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Label para mostrar el video
        self.label_video = ttk.Label(frame_video)
        self.label_video.pack(expand=True)
        
        # Frame para controles (derecha)
        frame_controles = ttk.LabelFrame(frame_principal, text="Controles", padding="10")
        frame_controles.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Selección de cámara
        ttk.Label(frame_controles, text="Cámara:").pack(anchor=tk.W, pady=(0, 5))
        self.combo_camaras = ttk.Combobox(frame_controles, textvariable=self.camara_index, 
                                          state="readonly", width=20)
        self.combo_camaras.pack(fill=tk.X, pady=(0, 10))
        self.combo_camaras.bind('<<ComboboxSelected>>', self.cambiar_camara)
        
        tk.Label(frame_controles, text="Selecciona un modelo monocular:", font=("Arial", 14)).pack(anchor=tk.W, pady=10)

        self.combo_models = ttk.Combobox(frame_controles, textvariable=self.selected, state="readonly", values=self.models, width=20)
        self.combo_models.pack(fill=tk.X, pady=(0, 10))
        self.combo_models.bind('<<ComboboxSelected>>', self.show_selected_model)
        
        # Botones de control
        ttk.Button(frame_controles, text="Iniciar cámara", 
                  command=self.iniciar_camara).pack(fill=tk.X, pady=5)
        
        ttk.Button(frame_controles, text="Detener cámara", 
                  command=self.detener_camara).pack(fill=tk.X, pady=5)
        ttk.Button(frame_controles, text="Capturar foto", 
                  command=self.capturar_foto).pack(fill=tk.X, pady=5)
        ttk.Button(frame_controles, text="Predecir profundidad", 
                  command=self.predict_depth).pack(fill=tk.X, pady=5)
        
        # Separador
        ttk.Separator(frame_controles, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # Información
        ttk.Label(frame_controles, text="Información:").pack(anchor=tk.W)
        self.label_info = ttk.Label(frame_controles, text="Cámara detenida", 
                                    foreground="gray")
        self.label_info.pack(anchor=tk.W, pady=5)
        
        # Resolución
        ttk.Label(frame_controles, text="Resolución:").pack(anchor=tk.W, pady=(10, 0))
        self.frame_resolucion = ttk.Frame(frame_controles)
        self.frame_resolucion.pack(fill=tk.X, pady=5)
        
        ttk.Label(self.frame_resolucion, text="Ancho:").pack(side=tk.LEFT, padx=(0, 5))
        self.spin_ancho = ttk.Spinbox(self.frame_resolucion, from_=320, to=500, 
                                       width=6, increment=160)
        self.spin_ancho.pack(side=tk.LEFT, padx=(0, 10))
        self.spin_ancho.set(640)
        
        ttk.Label(self.frame_resolucion, text="Alto:").pack(side=tk.LEFT, padx=(0, 5))
        self.spin_alto = ttk.Spinbox(self.frame_resolucion, from_=240, to=1080, 
                                      width=6, increment=120)
        self.spin_alto.pack(side=tk.LEFT)
        self.spin_alto.set(480)
        
        ttk.Button(frame_controles, text="Aplicar resolución", 
                  command=self.aplicar_resolucion).pack(fill=tk.X, pady=5)
    
    def detectar_camaras(self):
        """Detecta las cámaras disponibles en el sistema"""
        indices_disponibles = []
        
        # Probar los primeros 10 índices de cámara
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                indices_disponibles.append(str(i))
                cap.release()
        
        if indices_disponibles:
            self.combo_camaras['values'] = indices_disponibles
            self.combo_camaras.set('0')
        else:
            self.combo_camaras.set('No se encontraron cámaras')
            messagebox.showwarning("Advertencia", "No se detectaron cámaras en el sistema")
    
    def cambiar_camara(self, event=None):
        """Cambia a la cámara seleccionada"""
        if self.camara_activa:
            # Si la cámara está activa, reiniciar con la nueva cámara
            self.detener_camara()
            self.iniciar_camara()
    
    def aplicar_resolucion(self):
        """Aplica la resolución seleccionada"""
        if self.camara and self.camara_activa:
            ancho = int(self.spin_ancho.get())
            alto = int(self.spin_alto.get())
            self.camara.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            self.camara.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
            self.label_info.config(text=f"Resolución aplicada: {ancho}x{alto}")
    
    def iniciar_camara(self):
        """Inicia la captura de video"""
        if self.camara_activa:
            messagebox.showinfo("Info", "La cámara ya está activa")
            return
        
        try:
            # Obtener el índice de la cámara seleccionada
            indice = int(self.camara_index.get())
            self.camara = cv2.VideoCapture(indice)
            
            if not self.camara.isOpened():
                messagebox.showerror("Error", f"No se pudo abrir la cámara {indice}")
                return
            
            # Aplicar resolución
            ancho = int(self.spin_ancho.get())
            alto = int(self.spin_alto.get())
            self.camara.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            self.camara.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
            
            # Obtener resolución real (puede variar según la cámara)
            real_ancho = int(self.camara.get(cv2.CAP_PROP_FRAME_WIDTH))
            real_alto = int(self.camara.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            self.camara_activa = True
            self.label_info.config(text=f"Cámara activa\nResolución: {real_ancho}x{real_alto}", 
                                   foreground="green")
            
            # Iniciar el hilo de captura
            self.hilo_camara = threading.Thread(target=self.mostrar_video, daemon=True)
            self.hilo_camara.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo iniciar la cámara: {str(e)}")
    
    def mostrar_video(self):
        """Función que ejecuta el hilo para mostrar el video"""
        while self.camara_activa:
            ret, frame = self.camara.read()
            
            if ret:
                # Convertir de BGR (OpenCV) a RGB (PIL)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convertir a imagen PIL
                imagen_pil = Image.fromarray(frame_rgb)
                
                # Redimensionar para mantener proporción y ajustar al label
                label_width = self.label_video.winfo_width()
                label_height = self.label_video.winfo_height()
                
                if label_width > 1 and label_height > 1:  # Si el label tiene tamaño
                    # Mantener proporción
                    imagen_pil.thumbnail((label_width, label_height), Image.Resampling.LANCZOS)
                
                # Convertir a formato compatible con Tkinter
                imagen_tk = ImageTk.PhotoImage(image=imagen_pil)
                
                # Actualizar el label con la nueva imagen
                self.label_video.config(image=imagen_tk)
                self.label_video.image = imagen_tk  # Mantener referencia
            
            # Pequeña pausa para no saturar el procesador
            self.window.after(10)
        
        # Cuando se detiene la cámara, liberar recursos
        if self.camara:
            self.camara.release()
            self.camara = None
    
    def detener_camara(self):
        """Detiene la captura de video"""
        self.camara_activa = False
        if self.hilo_camara:
            self.hilo_camara.join(timeout=1)
        
        self.label_video.config(image='')
        self.label_info.config(text="Cámara detenida", foreground="gray")
    
    def capturar_foto(self):
        """Captura el frame actual y lo guarda como imagen"""
        if not self.camara_activa:
            messagebox.showwarning("Advertencia", "La cámara no está activa")
            return
        
        ret, frame = self.camara.read()
        if ret:
            # Crear carpeta 'capturas' si no existe
            if not os.path.exists('capturas'):
                os.makedirs('capturas')
            
            # Generar nombre de archivo con timestamp

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            nombre_archivo = f"assets/screenshots/foto_{timestamp}.png"
            
            self.data_image["name"] = timestamp
            self.data_image["image_in"] = nombre_archivo
            self.data_image["image_out"] = None
            
            # Guardar la imagen
            cv2.imwrite(nombre_archivo, frame)
            messagebox.showinfo("Foto capturada", f"Foto guardada como:\n{nombre_archivo}")
        else:
            messagebox.showerror("Error", "No se pudo capturar la foto")
            
    def show_selected_model(self, event=None):
        selected_model = self.selected.get()
        if selected_model != "Selecciona un modelo":
            messagebox.showinfo("Modelo seleccionado", f"Has seleccionado el modelo: {selected_model}")
        else:
            messagebox.showwarning("Advertencia", "Por favor, selecciona un modelo válido.")

    def get_model(self) -> ModelDepth:
        selected_model = self.selected.get()
        print(f"Modelo seleccionado: {selected_model}")
        if selected_model == "DepthAnything V2":
            return DepthAnything()
        elif selected_model == "Metric3d V2":
            return Metric3d()
        else:
            return None
        
    def predict_depth(self):
        self.model = self.get_model()
        if self.data_image['image_in'] is None:
            messagebox.showwarning("Advertencia", "Por favor, captura una foto antes de predecir la profundidad")
            return

        if not self.model:
            messagebox.showwarning("Advertencia", "Por favor, selecciona un modelo monocular antes de capturar la foto")
            return
        self.model.get_infer_image(name=self.data_image['name'], image_in=self.data_image['image_in'], x=150, y=150)
        
    def __del__(self):
        """Destructor para asegurar liberación de recursos"""
        if hasattr(self, 'camara_activa') and self.camara_activa:
            self.detener_camara()