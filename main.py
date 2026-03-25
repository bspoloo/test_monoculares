import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
from classes.camara_app import CamaraApp

# window = tk.Tk()
# window.title("Modelos monoculares")
# window.geometry("400x300")

# models = ["DethpAnything V2", " Metric3d V2"]
# selected = tk.StringVar()

# tag = tk.Label(window, text="Selecciona un modelo monocular:", font=("Arial", 14))
# tag.pack(pady=10)

# combo = ttk.Combobox(window, textvariable=selected, values=models)
# combo.pack(pady=5)

# combo.set("Selecciona un modelo")

# def show_selected_model():
#     selected_model = selected.get()
#     if selected_model != "Selecciona un modelo":
#         messagebox.showinfo("Modelo seleccionado", f"Has seleccionado el modelo: {selected_model}")
#     else:
#         messagebox.showwarning("Advertencia", "Por favor, selecciona un modelo válido.")

# def on_button_click(model_name):
#     messagebox.showinfo("Modelo seleccionado", f"Has seleccionado el modelo: {model_name}")
    
# button = tk.Button(window, text="Modelo A", command=lambda: show_selected_model()("Modelo A"))
# button.pack(pady=5)

# window.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    app = CamaraApp(root)
    root.mainloop()