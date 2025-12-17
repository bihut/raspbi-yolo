import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading

# CONFIGURACIÓN
CAMERA_FILE = 'camaras.txt'
MODEL_PATH = 'yolov8n-pose.pt'
GRID_ROWS = 3
GRID_COLS = 3
MAX_CAMERAS = 9
PROCESS_WIDTH = 320 #640
PROCESS_HEIGHT = 240 #480


class CameraStream:
    def __init__(self, name, source):
        self.name = name
        self.source = source
        if self.source.isdigit():
            self.source = int(self.source)

        self.cap = cv2.VideoCapture(self.source)
        self.active = True

        if not self.cap.isOpened():
            self.active = False
            print(f"Error al conectar con {self.name}")

    def get_frame(self):
        if self.active:
            ret, frame = self.cap.read()
            if ret:
                return frame
            else:
                self.cap.release()
                self.cap = cv2.VideoCapture(self.source)
        return None

    def release(self):
        if self.cap:
            self.cap.release()


class CCTVApp:
    def __init__(self, root, camera_list):
        self.root = root
        self.root.title("Monitor CCTV con Detección de Pose (YOLOv8)")
        self.root.geometry("1280x800")

        print("Cargando modelo YOLO Pose...")
        self.model = YOLO(MODEL_PATH)

        self.streams = []
        self.panels = []

        self.setup_cameras(camera_list)
        self.create_grid()

        self.root.after(100, self.update_frames)

    def setup_cameras(self, raw_list):
        count = 0
        for item in raw_list:
            if count >= MAX_CAMERAS: break
            try:
                name, url = item.strip().split(',')
                cam = CameraStream(name.strip(), url.strip())
                self.streams.append(cam)
            except ValueError:
                print(f"Linea mal formada: {item}")
            count += 1

        while len(self.streams) < MAX_CAMERAS:
            self.streams.append(None)

    def create_grid(self):
        main_frame = tk.Frame(self.root, bg="black")
        main_frame.pack(fill=tk.BOTH, expand=True)

        for i in range(MAX_CAMERAS):
            row = i // GRID_COLS
            col = i % GRID_COLS

            # Contenedor gris
            cell_frame = tk.Frame(main_frame, bg="gray", bd=2, relief="groove")
            cell_frame.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)

            # --- CORRECCIÓN IMPORTANTE AQUÍ ---

            # 1. Crear los widgets
            # Ponemos bd=0 para quitar bordes feos al video
            lbl_video = tk.Label(cell_frame, bg="black", bd=0, highlightthickness=0)

            current_stream = self.streams[i]
            if current_stream:
                txt_status = f"Cámara conectada: {current_stream.name}"
                fg_color = "green"
            else:
                txt_status = "Cámara no definida"
                fg_color = "red"

            lbl_text = tk.Label(cell_frame, text=txt_status, bg="white", fg=fg_color, font=("Arial", 10, "bold"))

            # 2. Empaquetar: EL ORDEN IMPORTA
            # PRIMERO empaquetamos el TEXTO (abajo). Esto le asegura su espacio.
            lbl_text.pack(side=tk.BOTTOM, fill=tk.X)

            # SEGUNDO empaquetamos el VÍDEO. Ocupará "todo lo que sobre".
            lbl_video.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

            self.panels.append((lbl_video, lbl_text))

        # Grid uniforme
        for r in range(GRID_ROWS):
            main_frame.grid_rowconfigure(r, weight=1, uniform="row_group")
        for c in range(GRID_COLS):
            main_frame.grid_columnconfigure(c, weight=1, uniform="col_group")

    def update_frames(self):
        for i, stream in enumerate(self.streams):
            lbl_video = self.panels[i][0]

            if stream is not None and stream.active:
                frame = stream.get_frame()
                if frame is not None:
                    # Inferencia YOLO (resolución baja para velocidad)
                    frame_resized = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
                    results = self.model(frame_resized, verbose=False, conf=0.5, imgsz=PROCESS_WIDTH)
                    annotated_frame = results[0].plot()

                    img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)

                    # Redimensionado dinámico al hueco real disponible
                    panel_width = lbl_video.winfo_width()
                    panel_height = lbl_video.winfo_height()

                    if panel_width > 1 and panel_height > 1:
                        img_pil = img_pil.resize((panel_width, panel_height), Image.LANCZOS)

                    img_tk = ImageTk.PhotoImage(image=img_pil)

                    lbl_video.configure(image=img_tk)
                    lbl_video.image = img_tk
                else:
                    self.panels[i][1].config(text=f"ERROR: {stream.name}", fg="orange")

        self.root.after(10, self.update_frames)

    def on_close(self):
        print("Cerrando conexiones...")
        for s in self.streams:
            if s: s.release()
        self.root.destroy()


def load_camera_file():
    try:
        with open(CAMERA_FILE, 'r') as f:
            return f.readlines()
    except FileNotFoundError:
        print(f"No se encontró {CAMERA_FILE}, creando lista vacía.")
        return []


if __name__ == "__main__":
    root = tk.Tk()
    cameras = load_camera_file()
    app = CCTVApp(root, cameras)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()