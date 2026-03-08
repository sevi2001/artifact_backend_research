"""
Generate demo placeholder images and audio files for all artifacts in metadata.xlsx
Run once: python generate_demo_assets.py
"""
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import struct
import wave
import math
import os

meta = pd.read_excel("data/metadata.xlsx")

# Color palette per category
CATEGORY_COLORS = {
    "Ancient_Mask": (139, 90, 43),
    "Royal_Sword": (70, 70, 120),
    "Kandyan_Crown": (180, 140, 30),
    "Pottery_Vase": (160, 82, 45),
    "Statues_sculptures": (80, 100, 80),
}

# Audio tone per category (Hz)
CATEGORY_TONES = {
    "Ancient_Mask": 262,      # C4
    "Royal_Sword": 330,       # E4
    "Kandyan_Crown": 392,     # G4
    "Pottery_Vase": 294,      # D4
    "Statues_sculptures": 349, # F4
}

os.makedirs("data/images", exist_ok=True)
os.makedirs("data/audio", exist_ok=True)


def generate_image(filename, title, category, artifact_id):
    """Generate a placeholder image with category color and title text."""
    path = f"data/images/{filename}"
    if os.path.exists(path):
        return

    bg_color = CATEGORY_COLORS.get(category, (100, 100, 100))
    img = Image.new("RGB", (400, 400), bg_color)
    draw = ImageDraw.Draw(img)

    # Draw a decorative border
    border = 15
    lighter = tuple(min(c + 60, 255) for c in bg_color)
    draw.rectangle([border, border, 400 - border, 400 - border], outline=lighter, width=3)

    # Draw category icon placeholder (circle)
    cx, cy = 200, 140
    r = 60
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=lighter, outline="white", width=2)

    # Category symbol text
    symbols = {
        "Ancient_Mask": "M",
        "Royal_Sword": "S",
        "Kandyan_Crown": "C",
        "Pottery_Vase": "V",
        "Statues_sculptures": "St",
    }
    symbol = symbols.get(category, "?")
    try:
        font_large = ImageFont.truetype("arial.ttf", 48)
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_id = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font_large = ImageFont.load_default()
        font_title = font_large
        font_id = font_large

    # Symbol
    bbox = draw.textbbox((0, 0), symbol, font=font_large)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw // 2, cy - th // 2), symbol, fill="white", font=font_large)

    # Title (wrap if needed)
    display_title = title if len(title) <= 30 else title[:27] + "..."
    bbox = draw.textbbox((0, 0), display_title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text((200 - tw // 2, 240), display_title, fill="white", font=font_title)

    # Category label
    cat_label = category.replace("_", " ")
    bbox = draw.textbbox((0, 0), cat_label, font=font_id)
    tw = bbox[2] - bbox[0]
    draw.text((200 - tw // 2, 280), cat_label, fill=lighter, font=font_id)

    # ID badge
    id_text = f"#{artifact_id}"
    bbox = draw.textbbox((0, 0), id_text, font=font_id)
    tw = bbox[2] - bbox[0]
    draw.text((200 - tw // 2, 320), id_text, fill="white", font=font_id)

    img.save(path, "JPEG", quality=85)


def generate_audio(audio_path, category, duration_sec=3):
    """Generate a short WAV tone as placeholder audio."""
    full_path = f"data/{audio_path}"
    if os.path.exists(full_path):
        return

    os.makedirs(os.path.dirname(full_path), exist_ok=True)

    sample_rate = 22050
    freq = CATEGORY_TONES.get(category, 300)
    n_samples = sample_rate * duration_sec

    with wave.open(full_path, "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)

        for i in range(n_samples):
            t = i / sample_rate
            # Fade in/out envelope
            envelope = 1.0
            if t < 0.1:
                envelope = t / 0.1
            elif t > duration_sec - 0.3:
                envelope = (duration_sec - t) / 0.3

            # Mix fundamental + harmonic for richer sound
            val = 0.6 * math.sin(2 * math.pi * freq * t)
            val += 0.3 * math.sin(2 * math.pi * freq * 2 * t)
            val += 0.1 * math.sin(2 * math.pi * freq * 3 * t)

            sample = int(val * envelope * 16000)
            sample = max(-32768, min(32767, sample))
            wav.writeframes(struct.pack("<h", sample))


print(f"Generating assets for {len(meta)} artifacts...")

for _, row in meta.iterrows():
    aid = row["id"]
    filename = row["filename"]
    category = row["category"]
    title = str(row["title"])
    audio = row.get("tourist_audio", None)

    generate_image(filename, title, category, aid)

    if pd.notna(audio):
        # Audio path in metadata is like "audio/ancient_mask_1.mp3" but we generate .wav
        wav_path = str(audio).replace(".mp3", ".wav")
        generate_audio(wav_path, category)

    if aid % 50 == 0:
        print(f"  ...generated {aid} assets")

print("Done! All demo assets generated.")
