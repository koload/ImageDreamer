import os
import io
import random
import numpy as np
import cv2
from rembg import remove
from PIL import Image, ImageOps, ImageEnhance

# ==========================================
# KONFIGURACJA
# ==========================================
TARGET_HD_WIDTH = 3800

# 45 seems valid for now
MIN_CAT_SIZE_PX = 45 

# ==========================================
# NARZĘDZIA POMOCNICZE
# ==========================================

def ask_user_yes_no(question):
    while True:
        print(f"PYTANIE: {question} (t/n): ", end="", flush=True)
        response = input().lower().strip()
        if response in ['t', 'y', 'tak', 'yes']: return True
        if response in ['n', 'no', 'nie']: return False

def get_unique_filename(base_path):
    if not os.path.exists(base_path): return base_path
    filename, extension = os.path.splitext(base_path)
    counter = 1
    while True:
        new_path = f"{filename}_{counter}{extension}"
        if not os.path.exists(new_path): return new_path
        counter += 1

def resize_proportional(img, target_width):
    if target_width < 1: target_width = 1
    w_percent = (target_width / float(img.size[0]))
    h_size = int((float(img.size[1]) * float(w_percent)))
    if h_size < 1: h_size = 1
    return img.resize((target_width, h_size), Image.Resampling.LANCZOS)

def prepare_source_block_smart(img_rgba):
    enhancer = ImageEnhance.Contrast(img_rgba)
    img = enhancer.enhance(1.2)
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(1.1)
    return img

def colorize_dynamic_fast(img_rgba, color_rgb):
    alpha = img_rgba.getchannel('A')
    gray = img_rgba.convert('L')
    colorized = ImageOps.colorize(gray, black="black", white=color_rgb)
    colorized.putalpha(alpha)
    return colorized

def get_mse_error_fast(arr1, arr2):
    return np.mean((arr1 - arr2) ** 2)

# ==========================================
# ETAP 1: SUROWCE
# ==========================================
def process_images_interactive():
    base_folder = "input"
    output_folder = os.path.join(base_folder, "processed")
    
    if not os.path.exists(base_folder):
        os.makedirs(base_folder)
        return []
    if not os.path.exists(output_folder): os.makedirs(output_folder)

    existing = [os.path.join(output_folder, f) for f in os.listdir(output_folder) if f.endswith('_processed.png')]
    inputs = [f for f in os.listdir(base_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', 'webp'))]
    
    if existing:
        print(f"\nZnaleziono {len(existing)} gotowych klocków.")
        if not ask_user_yes_no("Czy usunąć i generować nowe?"):
            return existing
            
    for f in existing: os.remove(f)
    processed_files = []
    
    print("\n--- Generowanie klocków ---")
    for filename in inputs:
        print(f"Przetwarzanie: {filename}...")
        try:
            file_path = os.path.join(base_folder, filename)
            with open(file_path, 'rb') as f: input_data = f.read()
            output_data = remove(input_data)
            img = Image.open(io.BytesIO(output_data)).convert("RGBA")
            save_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_processed.png")
            img.save(save_path)
            processed_files.append(save_path)
        except Exception as e: print(f"Błąd: {e}")
        
    return processed_files

# ==========================================
# ETAP 3: AI + LIVE (LOGIKA FAZOWA)
# ==========================================
def ai_paint_details(target_path, source_path, output_path, iterations=50000):
    final_output = get_unique_filename(output_path)
    
    # 1. Przygotowanie obrazów
    print("\n--- Inicjalizacja HD ---")
    target_original = Image.open(target_path).convert("RGB")
    source_raw = Image.open(source_path).convert("RGBA")
    source_obj = prepare_source_block_smart(source_raw)

    print(f"Skalowanie do {TARGET_HD_WIDTH} px...")
    target_hd = resize_proportional(target_original, TARGET_HD_WIDTH)
    w, h = target_hd.size
    
    # 2. Tło startowe (puste)
    target_arr = np.array(target_hd).astype(np.float32)
    avg_color = target_arr.mean(axis=(0, 1)).astype(int)
    current_canvas = Image.new("RGBA", (w, h), tuple(avg_color) + (255,))
    current_arr = np.array(current_canvas.convert("RGB")).astype(np.float32)

    # 3. Przygotowanie siatki "Dużych Kotów" (Podkład)
    print("Przygotowanie fazy wypełniania...")
    # --- ZMIANA: Koty startowe są teraz OGROMNE (40% szerokości) ---
    big_cat_w = int(w * 0.40) 
    # --- ZMIANA: Bardzo gęsty krok (duży overlap), żeby nie było dziur ---
    step = int(big_cat_w * 0.25) 
    
    fill_queue = []
    # Generujemy listę punktów do wypełnienia
    for y in range(-step, h + step, step): # Zaczynamy wcześniej i kończymy później dla pewności
        for x in range(-step, w + step, step):
            # Większy jitter dla większych kotów
            jx = x + random.randint(-100, 100)
            jy = y + random.randint(-100, 100)
            fill_queue.append((jx, jy))
    
    # Mieszamy kolejność
    random.shuffle(fill_queue)
    
    # Przygotowujemy przeskalowanego dużego kota raz (optymalizacja)
    big_cat_template = resize_proportional(source_obj, big_cat_w)
    
    print(f"Liczba GIGANTYCZNYCH kotów do wstawienia na start: {len(fill_queue)}")

    # --- OKNO PODGLĄDU ---
    WINDOW_NAME = "AI ARTIST VIEW (HD)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

    def show_preview(arr_rgb):
        preview_img = np.clip(arr_rgb, 0, 255).astype(np.uint8)
        preview_bgr = cv2.cvtColor(preview_img, cv2.COLOR_RGB2BGR)
        h_prev, w_prev = preview_bgr.shape[:2]
        scale = 1000 / w_prev
        preview_small = cv2.resize(preview_bgr, (0,0), fx=scale, fy=scale)
        cv2.imshow(WINDOW_NAME, preview_small)

    print("\n" + "="*50)
    print("GOTOWE. Otwieram puste okno.")
    print("Wciśnij SPACJĘ, aby zobaczyć magię!")
    print("="*50 + "\n")
    
    show_preview(current_arr)
    cv2.waitKey(0)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)

    # --- PĘTLA GŁÓWNA ---
    accepted = 0
    max_detail_size = int(w * 0.12)
    
    try:
        # Pętla wykonuje się tyle razy ile trzeba na detale + faza wypełniania
        total_loops = iterations + len(fill_queue)
        
        for i in range(total_loops):
            
            # === FAZA 1: WYPEŁNIANIE TŁA (SZYBKA IAGRESYWNA) ===
            if fill_queue:
                cx, cy = fill_queue.pop()
                # Zabezpieczenie krawędzi (ale pozwalamy wyjść trochę poza ekran)
                cx = np.clip(cx, -big_cat_w//2, w + big_cat_w//2)
                cy = np.clip(cy, -big_cat_w//2, h + big_cat_w//2)

                # Kolor pobieramy z bezpiecznego zakresu
                safe_cx = np.clip(cx, 0, w-1)
                safe_cy = np.clip(cy, 0, h-1)
                target_color = tuple(target_arr[safe_cy, safe_cx].astype(int))
                
                # Używamy przygotowanego GIGANTYCZNEGO szablonu
                tile = big_cat_template.rotate(random.randint(0, 360), expand=True, resample=Image.NEAREST)
                tile = colorize_dynamic_fast(tile, target_color)
                
                is_fill_phase = True
            
            # === FAZA 2: DETALOWANIE (PRECYZYJNA) ===
            else:
                is_fill_phase = False
                cx = random.randint(0, w - 1)
                cy = random.randint(0, h - 1)
                target_color = tuple(target_arr[cy, cx].astype(int))
                
                size = random.randint(MIN_CAT_SIZE_PX, max_detail_size)
                tile = resize_proportional(source_obj, size)
                tile = tile.rotate(random.randint(0, 360), expand=True, resample=Image.NEAREST)
                tile = colorize_dynamic_fast(tile, target_color)

            # --- WKLEJANIE (wspólne dla obu faz) ---
            px = int(cx - tile.width // 2)
            py = int(cy - tile.height // 2)

            bx1, by1 = max(0, px), max(0, py)
            bx2, by2 = min(w, px + tile.width), min(h, py + tile.height)
            if bx2 <= bx1 or by2 <= by1: continue

            region_current = current_arr[by1:by2, bx1:bx2]
            
            tile_arr = np.array(tile).astype(np.float32)
            ox1, oy1 = bx1 - px, by1 - py
            ox2, oy2 = ox1 + (bx2 - bx1), oy1 + (by2 - by1)
            tile_crop = tile_arr[oy1:oy2, ox1:ox2]

            alpha = tile_crop[:, :, 3] / 255.0
            alpha = np.dstack((alpha, alpha, alpha))
            region_test = (tile_crop[:, :, :3] * alpha) + (region_current * (1.0 - alpha))

            # DECYZJA: Czy akceptujemy zmianę?
            if is_fill_phase:
                # W fazie wypełniania AKCEPTUJEMY WSZYSTKO
                current_arr[by1:by2, bx1:bx2] = region_test
                accepted += 1
                # Odświeżamy bardzo często w fazie wypełniania
                if i % 2 == 0: 
                    show_preview(current_arr)
                    cv2.waitKey(1)
            else:
                # W fazie detali sprawdzamy błąd
                region_target = target_arr[by1:by2, bx1:bx2]
                err_old = get_mse_error_fast(region_current, region_target)
                err_new = get_mse_error_fast(region_test, region_target)

                if err_new < err_old:
                    current_arr[by1:by2, bx1:bx2] = region_test
                    accepted += 1

            # Odświeżanie w fazie detali
            if not is_fill_phase and i % 100 == 0:
                print(f"Iteracja: {i}/{total_loops} | Detale: {accepted}", end="\r")
                show_preview(current_arr)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

    except KeyboardInterrupt:
        print("\nPrzerwano.")
    finally:
        cv2.destroyAllWindows()

    print(f"\nZapisywanie: {final_output}")
    final_img = Image.fromarray(np.clip(current_arr, 0, 255).astype(np.uint8))
    final_img.save(final_output)
    print("GOTOWE!")

if __name__ == "__main__":
    processed = process_images_interactive()
    target_img = "target.jpg"

    if processed and os.path.exists(target_img):
        ai_paint_details(target_img, processed[0], "result.png", iterations=40000)
    else:
        print("\nBrak plików.")