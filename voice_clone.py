import os
import torch
from TTS.api import TTS

# Ensure models are downloaded to the E: drive (current project directory)
os.environ["TTS_HOME"] = os.path.join(os.getcwd(), ".cache", "tts")
os.environ["HF_HOME"] = os.path.join(os.getcwd(), ".cache", "huggingface")

def clone_voice(text, speaker_wavs, output_path="output.wav", language="en"):
    """
    Clones a voice using XTTS v2 and synthesizes text to speech.
    
    Args:
        text (str): The text to speak.
        speaker_wavs (list): List of paths to voice samples (.wav).
        output_path (str): Path to save the output audio.
        language (str): Language code (e.g., 'en', 'hi').
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize TTS with XTTS v2 model
    # Note: This will download the model (~2GB) on first run
    print("Loading XTTS v2 model...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    
    print(f"Synthesizing speech for: '{text}'")
    tts.tts_to_file(
        text=text,
        speaker_wav=speaker_wavs,
        language=language,
        file_path=output_path
    )
    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    # Check for voice samples in the samples/ directory
    sample_dir = "samples"
    if not os.path.exists(sample_dir):
        os.makedirs(sample_dir)
        
    samples = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(".wav")]
    
    if not samples:
        print(f"Error: No .wav samples found in '{sample_dir}' directory.")
        print("Please place your voice samples (6-30s clean audio) in the samples/ folder.")
    else:
        text_to_speak = "Hey, what's up! This is exactly how I sound when I talk."
        clone_voice(text_to_speak, samples)
