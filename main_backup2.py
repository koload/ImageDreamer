import os
import cv2
import numpy as np
import random
from PIL import Image, ImageOps, ImageEnhance
from rembg import remove
import torch
import torchvision.transforms as T
from torchvision.models import vgg19, VGG19_Weights

# --- KONFIGURACJA ---
INPUT_TARGET = "target.jpg"
INPUT_BLOCK = "block.jpg"
OUTPUT_FILE = "final_corrected_result.png"

# Parametry
BASE_LAYER_TILES = 6000
AI_DETAIL_TILES = 25000 
MIN_SIZE = 15
MAX_SIZE = 90
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class UltimateMosaicAgent:
    def __init__(self, target_path, block_path):
        print(f"-> [INIT] Wczytywanie na: {DEVICE}")
        self.target_pil = Image.open(target_path).convert("RGBA")
        self.w, self.h = self.target_pil.size
        
        # Tło
        avg_color = np.array(self.target_pil).mean(axis=(0,1)).astype(int)
        bg_color = tuple(avg_color[:3])
        self.canvas_pil = Image.new("RGBA", (self.w, self.h), bg_color + (255,))
        
        # Matematyka
        self.target_arr = np.array(self.target_pil.convert("RGB")).astype(np.int16)
        self.canvas_arr = np.full((self.h, self.w, 3), avg_color[:3], dtype=np.int16)
        
        # Gradienty
        self.target_cv = cv2.cvtColor(np.array(self.target_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(self.target_cv, cv2.COLOR_BGR2GRAY)
        self.gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        self.source_block = self._prepare_block(block_path)
        self.feature_map = self._generate_neural_map()

    def _prepare_block(self, path):
        print("[REMBG] Przygotowanie klocka...")
        with open(path, 'rb') as f: data = f.read()
        clean_data = remove(data)
        from io import BytesIO
        img = Image.open(BytesIO(clean_data)).convert("RGBA")
        return ImageEnhance.Sharpness(img).enhance(1.5)

    def _generate_neural_map(self):
        print("[VGG-19] Analiza obrazu...")
        model = vgg19(weights=VGG19_Weights.DEFAULT).features.to(DEVICE).eval()
        preprocess = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        input_tensor = preprocess(self.target_pil.convert("RGB").resize((512, 512))).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            features = model(input_tensor)
        activation_map = torch.mean(features, dim=1).squeeze().cpu().numpy()
        activation_map = (activation_map - activation_map.min()) / (activation_map.max() - activation_map.min())
        neural_map = cv2.resize(activation_map, (self.w, self.h))
        return neural_map

    def get_rotation(self, x, y):
        if x < 0 or x >= self.w or y < 0 or y >= self.h: return random.randint(0, 360)
        gx_val, gy_val = self.gx[y, x], self.gy[y, x]
        mag = np.sqrt(gx_val**2 + gy_val**2)
        if mag < 20: return random.randint(-90, 90)
        return np.degrees(np.arctan2(gy_val, gx_val))

    def get_smart_color(self, cx, cy, size):
        r = size // 2
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(self.w, cx + r), min(self.h, cy + r)
        
        # Wycinamy fragment oryginału
        region = self.target_pil.crop((x1, y1, x2, y2))
        
        # Sprawdzamy czy nie jest pusty
        stat = ImageOps.grayscale(region).getextrema()
        if stat is None: return None
        
        # Obliczamy średni kolor
        arr = np.array(region)
        # Ignorujemy przezroczyste piksele w obliczaniu średniej
        if arr.shape[2] == 4:
            mask = arr[:,:,3] > 0
            if mask.sum() == 0: return None
            avg_color = arr[mask].mean(axis=0).astype(int)
        else:
            avg_color = arr.mean(axis=(0,1)).astype(int)
            
        return tuple(avg_color[:3])

    def place_tile(self, cx, cy, size, rotation_jitter=10):
        # Używamy nowej funkcji Smart Color
        color = self.get_smart_color(cx, cy, size)
        if color is None: return False
        r, g, b = color

        brush = self.source_block.resize((size, size), Image.Resampling.LANCZOS)
        
        # Kolorowanie
        brush_gray = ImageOps.grayscale(brush)
        brush_colored = ImageOps.colorize(brush_gray, black="black", white=(r, g, b))
        brush_colored.putalpha(brush.split()[3])

        # Obrót
        angle = self.get_rotation(cx, cy)
        final_brush = brush_colored.rotate(-angle - 90 + random.randint(-rotation_jitter, rotation_jitter), expand=True, resample=Image.BICUBIC)
        
        paste_x = cx - final_brush.width // 2
        paste_y = cy - final_brush.height // 2
        
        self.canvas_pil.paste(final_brush, (paste_x, paste_y), final_brush)
        
        # Aktualizacja mapy
        x1, y1 = max(0, paste_x), max(0, paste_y)
        x2, y2 = min(self.w, paste_x + final_brush.width), min(self.h, paste_y + final_brush.height)
        if x2 > x1 and y2 > y1:
            updated_chunk = self.canvas_pil.crop((x1, y1, x2, y2))
            self.canvas_arr[y1:y2, x1:x2] = np.array(updated_chunk.convert("RGB"))
        return True

    def find_best_hole_neural(self):
        candidates = 40
        best_x, best_y, max_score = 0, 0, -1
        for _ in range(candidates):
            cx, cy = random.randint(0, self.w - 1), random.randint(0, self.h - 1)
            t_p, c_p = self.target_arr[cy, cx], self.canvas_arr[cy, cx]
            color_error = np.sum(np.abs(t_p - c_p))
            neural_importance = self.feature_map[cy, cx]
            total_score = color_error * (1.0 + neural_importance * 3.0)
            if total_score > max_score:
                max_score, best_x, best_y = total_score, cx, cy
        return best_x, best_y, max_score, self.feature_map[best_y, best_x]

    def generate(self):
        print(f"[START] Generowanie (Smart Color Correction)...")
        
        print(f"\nFaza 1: Podkład...")
        for i in range(BASE_LAYER_TILES):
            cx, cy = random.randint(0, self.w - 1), random.randint(0, self.h - 1)
            size = random.randint(int(MAX_SIZE*0.6), MAX_SIZE)
            self.place_tile(cx, cy, size, rotation_jitter=30)
            if i % 1000 == 0: print(f"   Podkład: {i}/{BASE_LAYER_TILES}", end="\r")

        print(f"\n\nFaza 2: VGG-19 Detal...")
        for i in range(AI_DETAIL_TILES):
            if i % 500 == 0: print(f"   AI Detal: {i}/{AI_DETAIL_TILES}", end="\r")
            
            cx, cy, score, neural_weight = self.find_best_hole_neural()
            if score < 20: cx, cy = random.randint(0, self.w - 1), random.randint(0, self.h - 1)

            target_scale = 1.0 - (neural_weight * 0.9) 
            scale_factor = (target_scale * random.uniform(0.7, 1.1)) ** 2.0
            scale_factor = np.clip(scale_factor, 0.0, 1.0)
            current_size = int(MIN_SIZE + (MAX_SIZE - MIN_SIZE) * scale_factor)

            self.place_tile(cx, cy, current_size, rotation_jitter=15)

        print(f"\n-> Zapisywanie: {OUTPUT_FILE}")
        ImageEnhance.Sharpness(self.canvas_pil.convert("RGB")).enhance(1.4).save(OUTPUT_FILE)
        print("-> Gotowe.")

if __name__ == "__main__":
    if not os.path.exists(INPUT_TARGET) or not os.path.exists(INPUT_BLOCK):
        print("Brak plików!")
    else:
        agent = UltimateMosaicAgent(INPUT_TARGET, INPUT_BLOCK)
        agent.generate()