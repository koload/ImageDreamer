import os
import io
import random
import numpy as np
import cv2
from rembg import remove
from PIL import Image, ImageOps, ImageEnhance

# ==========================================
# KONFIGURACJA JAKOŚCI
# ==========================================
# Docelowa szerokość obrazu w pikselach. 
# 3000-4000 to standard dla druku/HD. Im więcej, tym wyraźniejsze koty, ale wolniej działa.
TARGET_HD_WIDTH = 3800 

# Minimalny rozmiar pojedynczego kota (w pikselach).
# Jeśli dasz tu 40, to żaden kot nie będzie mniejszy niż 40px (będzie czytelny).
MIN_CAT_SIZE_PX = 45 

# ==========================================
# NARZĘDZIA POMOCNICZE
# ==========================================

def ask_user_yes_no(question):
    while True:
        print(f"PYTANIE: {question} (t/n): ", end="", flush=True)
        response = input().lower().strip()
        if response in ['t', 'y', 'tak', 'yes']:
            return True
        if response in ['n', 'no', 'nie']:
            return False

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
        print(f"Stworzono folder '{base_folder}'. Wrzuć tam zdjęcie!")
        return []
    if not os.path.exists(output_folder): os.makedirs(output_folder)

    existing = [os.path.join(output_folder, f) for f in os.listdir(output_folder) if f.endswith('_processed.png')]
    inputs = [f for f in os.listdir(base_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', 'webp'))]
    
    if not inputs and not existing:
        print("Brak zdjęć w folderze input.")
        return []

    if existing:
        print(f"\nZnaleziono {len(existing)} gotowych klocków.")
        if not ask_user_yes_no("Czy chcesz je usunąć i wygenerować na nowo?"):
            print("-> Używam istniejących.")
            return existing

    print("\n--- ETAP 1: Generowanie klocków (AI U2-Net) ---")
    for f in existing: os.remove(f)
            
    processed_files = []
    for filename in inputs:
        print(f"Wycinanie tła: {filename}...")
        try:
            file_path = os.path.join(base_folder, filename)
            with open(file_path, 'rb') as f: input_data = f.read()
            output_data = remove(input_data)
            img = Image.open(io.BytesIO(output_data)).convert("RGBA")
            
            name_clean = os.path.splitext(filename)[0]
            save_path = os.path.join(output_folder, f"{name_clean}_processed.png")
            img.save(save_path)
            processed_files.append(save_path)
        except Exception as e: print(f"Błąd: {e}")
        
    return processed_files

# ==========================================
# ETAP 3: AI + LIVE PODGLĄD (ULTRA HD)
# ==========================================
def ai_paint_details(target_path, source_path, output_path, iterations=50000):
    final_output = get_unique_filename(output_path)
    
    print("\n--- PRZYGOTOWANIE HD ---")
    # 1. Wczytujemy oryginał
    target_original = Image.open(target_path).convert("RGB")
    source_raw = Image.open(source_path).convert("RGBA")
    source_obj = prepare_source_block_smart(source_raw)

    # 2. Skalujemy do Ultra HD
    print(f"Skalowanie obrazu roboczego do {TARGET_HD_WIDTH} px szerokości...")
    target_hd = resize_proportional(target_original, TARGET_HD_WIDTH)
    w, h = target_hd.size
    print(f"Nowa rozdzielczość robocza: {w}x{h}")

    # --- FUNDAMENT ---
    print("\n--- ETAP 2: Generowanie tła (JEDNOLITY KOLOR) ---")
    
    # Konwertujemy cel na tablicę, żeby obliczyć średni kolor
    target_arr = np.array(target_hd)
    
    # Obliczamy średni kolor całego zdjęcia (axis 0 i 1 to wysokość i szerokość)
    avg_color = target_arr.mean(axis=(0, 1)).astype(int)
    avg_color_tuple = tuple(avg_color)
    
    print(f"Obliczono średni kolor tła: {avg_color_tuple}")
    
    # Tworzymy płótno wypełnione tym jednym kolorem
    # (0,0,0,0) to przezroczystość, ale my chcemy kolor, więc dajemy pełne alpha=255
    current_canvas = Image.new("RGBA", (w, h), (avg_color_tuple[0], avg_color_tuple[1], avg_color_tuple[2], 255))

    # Konwersja płótna na tablicę do pracy algorytmu
    current_arr = np.array(current_canvas.convert("RGB")).astype(np.float32)
    target_arr = target_arr.astype(np.float32)

    # --- OKNO PODGLĄDU ---
    print("\n\n" + "="*50)
    print("GOTOWE DO STARTU!")
    print("Otworzyłem okno. Obraz jest wielki, więc podgląd jest pomniejszony.")
    print("Wciśnij SPACJĘ w oknie podglądu, żeby zacząć!")
    print("="*50 + "\n")

    WINDOW_NAME = "AI ARTIST VIEW (HD)"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

    # Funkcja do wyświetlania pomniejszonego podglądu
    def show_preview(arr_rgb):
        preview_img = np.clip(arr_rgb, 0, 255).astype(np.uint8)
        preview_bgr = cv2.cvtColor(preview_img, cv2.COLOR_RGB2BGR)
        
        # Obliczamy skalę żeby zmieściło się na ekranie (np. max 1000px)
        h_prev, w_prev = preview_bgr.shape[:2]
        scale = 1000 / w_prev
        preview_small = cv2.resize(preview_bgr, (0,0), fx=scale, fy=scale)
        
        cv2.imshow(WINDOW_NAME, preview_small)

    show_preview(current_arr)
    cv2.waitKey(0) 
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)
    
    print("--- START AI: Dorysowywanie detali (HD)... ---")

    accepted = 0
    # Max rozmiar 12% szerokości
    max_detail_size = int(w * 0.12) 

    try:
        for i in range(iterations):
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            target_color = tuple(target_arr[cy, cx].astype(int))
            
            # TU JEST KLUCZ DO JAKOŚCI:
            # Losujemy rozmiar, ale nie pozwalamy zejść poniżej MIN_CAT_SIZE_PX
            size = random.randint(MIN_CAT_SIZE_PX, max_detail_size)
            angle = random.randint(0, 360)

            # Używamy Lanczos dla lepszej jakości przy skalowaniu
            tile = resize_proportional(source_obj, size)
            tile = tile.rotate(angle, expand=True, resample=Image.NEAREST)
            tile = colorize_dynamic_fast(tile, target_color)

            px = cx - tile.width // 2
            py = cy - tile.height // 2

            bx1, by1 = max(0, px), max(0, py)
            bx2, by2 = min(w, px + tile.width), min(h, py + tile.height)
            if bx2 <= bx1 or by2 <= by1: continue

            region_target = target_arr[by1:by2, bx1:bx2]
            region_current = current_arr[by1:by2, bx1:bx2]
            
            tile_arr = np.array(tile).astype(np.float32)
            ox1, oy1 = bx1 - px, by1 - py
            ox2, oy2 = ox1 + (bx2 - bx1), oy1 + (by2 - by1)
            tile_crop = tile_arr[oy1:oy2, ox1:ox2]

            alpha = tile_crop[:, :, 3] / 255.0
            alpha = np.dstack((alpha, alpha, alpha))
            region_test = (tile_crop[:, :, :3] * alpha) + (region_current * (1.0 - alpha))

            err_old = get_mse_error_fast(region_current, region_target)
            err_new = get_mse_error_fast(region_test, region_target)

            if err_new < err_old:
                current_arr[by1:by2, bx1:bx2] = region_test
                accepted += 1
            
            # --- WIZUALIZACJA LIVE ---
            if i % 100 == 0:
                print(f"Iteracja: {i}/{iterations} | Detale: {accepted}", end="\r")
                show_preview(current_arr)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nPrzerwano na życzenie.")
                    break

    except KeyboardInterrupt:
        print("\nPrzerwano z konsoli.")
    finally:
        cv2.destroyAllWindows()

    print(f"\nZapisywanie wyniku HD: {final_output}...")
    final_img = Image.fromarray(np.clip(current_arr, 0, 255).astype(np.uint8))
    final_img.save(final_output)
    print("GOTOWE!")

if __name__ == "__main__":
    processed = process_images_interactive()
    target_img = "target.jpg"

    if processed and os.path.exists(target_img):
        # 40000 iteracji przy rozdzielczości HD da super efekt
        ai_paint_details(target_img, processed[0], "ai_mosaic_hd.png", iterations=40000)
    else:
        print("\nBŁĄD: Brak 'target.jpg' lub klocków.")