import streamlit as st
import os
import time
import spaces
from inference import loadAST, run_inference

st.set_page_config(page_title="AST Genre Predictor", page_icon="🎵")

# Path to where you extract the Kaggle model
MODEL_PATH = "best-ast-model.ckpt"

@st.cache_resource
def init_model():
    """Loads the model into CPU memory once at app startup."""
    if not os.path.exists(MODEL_PATH):
        return None
    return loadAST(MODEL_PATH)

st.title("🎵 Audio Genre Predictor (AST)")
st.markdown("Upload any popular audio format. The AST will slice it, run Test-Time Augmentation, and predict the genre.")

# Load model and display status
model = init_model()
if model is None:
    st.error(f"❌ Model weights not found at `{MODEL_PATH}`. Please upload the .ckpt file.")
    st.stop()
else:
    st.success("✅ Model loaded and active (CPU Standby).")

# ZeroGPU execution context
@spaces.GPU(duration=60)
def gpu_predict(audio_path, loaded_model):
    # The 'spaces' decorator intercepts "cuda" and routes it to an A100
    return run_inference(audio_path, loaded_model, device="cuda")

uploaded_file = st.file_uploader(
    "Upload Audio (wav, mp3, m4a, aac)", 
    type=['wav', 'mp3', 'm4a', 'aac', 'ogg', 'flac']
)

if uploaded_file is not None:
    st.audio(uploaded_file)
    
    if st.button("Predict Genre 🚀", use_container_width=True):
        # 1. Save buffer to temp file so librosa can decode it
        temp_path = f"temp_audio_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.info("🕒 Requesting ZeroGPU and processing audio...")
        start_time = time.time()

        try:
            # 2. Trigger the GPU inference
            genre = gpu_predict(temp_path, model)
            elapsed = time.time() - start_time
            
            st.success(f"### Predicted Genre: **{genre.upper()}**")
            st.caption(f"⏱️ Total prediction time: {elapsed:.2f} seconds.")
            
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.markdown("*Tip: Ensure the file is a valid audio format and is not corrupted.*")
        finally:
            # 3. Clean up the temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)