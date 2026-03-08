from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image
import pandas as pd
import io
import json
import os

app = FastAPI(title="Artifact Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all for demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (images and audio)
app.mount("/static/images", StaticFiles(directory="data/images"), name="images")
app.mount("/static/audio", StaticFiles(directory="data/audio"), name="audio")


# ----------------------------
# MODEL & METADATA
# ----------------------------
MODEL_PATH = "model/artifact_cnn_mobilenetv2_v2_20260102_153033.keras"
model = tf.keras.models.load_model(MODEL_PATH)

META_PATH = "data/metadata.xlsx"
meta = pd.read_excel(META_PATH)

# Load class labels JSON and convert to list sorted by index
CLASS_JSON_PATH = "model/class_labels_20260102_153033.json"
with open(CLASS_JSON_PATH, "r") as f:
    class_dict = json.load(f)

# Sorted list so indices match model outputs
CLASS_NAMES = [k for k, v in sorted(class_dict.items(), key=lambda item: item[1])]

IMG_SIZE = 224  # MobileNetV2 input size

# ----------------------------
# IMAGE PREPROCESSING
# ----------------------------
def preprocess_image(img: Image.Image) -> np.ndarray:
    """Resize and preprocess image for MobileNetV2"""
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

# ----------------------------
# ROUTES
# ----------------------------
@app.get("/")
def home():
    return {"status": "Artifact AI Backend Running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None, "metadata_rows": len(meta)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_array = preprocess_image(img)

        preds = model.predict(img_array)[0]
        index = int(np.argmax(preds))
        confidence = float(preds[index])
        category = CLASS_NAMES[index]

        suggestions = meta[meta["category"] == category].sort_values(
            "view_count", ascending=False
        )[["id", "title", "view_count"]].head(5).to_dict(orient="records")

        return {
            "predicted_category": category,
            "confidence": round(confidence * 100, 2),
            "suggested_artifacts": suggestions
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# -----------------------------------------
# QR BASED ARTIFACT FETCH WITH ROLE
# -----------------------------------------
@app.get("/artifact/{id}/{role}")
def get_artifact_by_id(id: int, role: str, request: Request):
    artifact_row = meta[meta["id"] == id]

    if artifact_row.empty:
        raise HTTPException(status_code=404, detail="Artifact not found")

    artifact = artifact_row.iloc[0].to_dict()

    # Convert NaN values to None for JSON serialization
    artifact = {k: (None if pd.isna(v) else v) for k, v in artifact.items()}

    # Role-based field mapping to rich metadata columns
    role_fields = {
        "tourist": ["tourist_description", "tourist_fun_facts"],
        "student": ["student_description", "student_mcq_questions", "student_mcq_options", "student_mcq_answers"],
        "teacher": ["teacher_description", "teacher_lesson_points"],
        "professor": ["professor_description", "professor_references"],
        "citizen": ["citizen_description", "citizen_cultural_note"],
    }

    fields = role_fields.get(role, [])
    personalized = {f: artifact.get(f) for f in fields}

    # Build image URL
    base_url = str(request.base_url).rstrip("/")
    filename = artifact.get("filename")
    image_url = f"{base_url}/static/images/{filename}" if filename else None

    # Build audio URL (files are .wav on disk)
    audio_ref = artifact.get("tourist_audio")
    audio_url = None
    if audio_ref:
        wav_name = str(audio_ref).replace("audio/", "").replace(".mp3", ".wav")
        audio_url = f"{base_url}/static/audio/{wav_name}"

    # view_count for popularity / hidden gem badge
    view_count = artifact.get("view_count")
    if view_count is not None:
        view_count = int(view_count)

    return {
        "id": artifact.get("id"),
        "title": artifact.get("title"),
        "category": artifact.get("category"),
        "tags": artifact.get("tags"),
        "image_url": image_url,
        "audio_url": audio_url,
        "view_count": view_count,
        "role": role,
        "personalized": personalized
    }


from googletrans import Translator

translator = Translator()


class TranslateRequest(BaseModel):
    text: str
    from_lang: str
    to_lang: str


@app.post("/translate")
async def translate_text(data: TranslateRequest):
    try:
        result = translator.translate(data.text, src=data.from_lang, dest=data.to_lang)
        return {"translated_text": result.text}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")


# -----------------------------------------
# AI-GENERATED DYNAMIC DESCRIPTIONS (Gemini)
# -----------------------------------------
import google.generativeai as genai

GEMINI_API_KEY = "AIzaSyCZr2YUBftOxtbP1dCCFRIndfLeSf7Lftc"
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")

ROLE_PROMPTS = {
    "tourist": (
        "You are a friendly and enthusiastic museum audio guide for international tourists visiting Sri Lanka. "
        "Describe the following museum artifact in 3-4 sentences. Be welcoming, highlight what makes it unique and special, "
        "and include an interesting or fun detail a visitor would remember. Keep it conversational and engaging. "
        "Each time you describe this artifact, vary your wording, perspective, and the fun detail you highlight."
    ),
    "student": (
        "You are an engaging museum educator for school students (ages 12-18) visiting a Sri Lankan museum. "
        "Describe the following artifact in 3-4 sentences. Make it educational but exciting — explain what it is, "
        "why it matters historically, and include a cool fact that would spark curiosity. Use simple, clear language. "
        "Each time you describe this artifact, vary your angle and the learning point you emphasize."
    ),
    "teacher": (
        "You are an academic museum consultant assisting teachers in preparing lessons. "
        "Describe the following artifact in 3-4 sentences. Focus on its educational value, historical context, "
        "and how it connects to broader curriculum topics. Suggest a discussion angle a teacher could use in class. "
        "Each time you describe this artifact, offer a different pedagogical perspective."
    ),
    "professor": (
        "You are a scholarly museum curator writing for university professors and researchers. "
        "Describe the following artifact in exactly 3-4 sentences using academic language. Highlight its research significance, "
        "archaeological context, and any notable scholarly debates around it. Keep it to a single concise paragraph. "
        "Each time you describe this artifact, vary the academic angle and the research themes you connect it to."
    ),
    "citizen": (
        "You are a passionate cultural heritage advocate speaking to Sri Lankan citizens about their national treasures. "
        "Describe the following artifact in 3-4 sentences. Emphasize its cultural significance, connection to Sri Lankan identity, "
        "and why it matters for preserving heritage. Speak with warmth and national pride. "
        "Each time you describe this artifact, highlight a different aspect of its cultural importance."
    ),
}


class GenerateDescriptionRequest(BaseModel):
    artifact_id: int
    role: str


@app.post("/generate-description")
async def generate_description(data: GenerateDescriptionRequest):
    artifact_row = meta[meta["id"] == data.artifact_id]
    if artifact_row.empty:
        raise HTTPException(status_code=404, detail="Artifact not found")

    artifact = artifact_row.iloc[0].to_dict()
    artifact = {k: (None if pd.isna(v) else v) for k, v in artifact.items()}

    title = artifact.get("title", "Unknown Artifact")
    category = artifact.get("category", "Unknown")
    tags = artifact.get("tags", "")

    role_prompt = ROLE_PROMPTS.get(data.role, ROLE_PROMPTS["tourist"])

    prompt = (
        f"{role_prompt}\n\n"
        f"Artifact: {title}\n"
        f"Category: {category}\n"
        f"Tags: {tags}\n\n"
        f"Generate a fresh, unique description now:"
    )

    try:
        response = gemini_model.generate_content(prompt)
        return {"description": response.text}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"AI generation failed: {str(e)}")

