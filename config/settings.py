import os
from pathlib import Path

class Config:
    # Audio settings
    SAMPLE_RATE = 16000
    CHUNK_SIZE = 1024
    AUDIO_FORMAT = "wav"
    
    # Recording settings
    RECORDING_DURATION = 60  # seconds, 0 for continuous
    
    # Model settings
    WHISPER_MODEL = "medium"  # small, base, medium, large (medium iyi denge)
    SUMMARIZATION_MODEL = "microsoft/DialoGPT-medium"
    
    # Turkish specific models
    TURKISH_SUMMARIZATION_MODEL = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
    
    # Performance settings
    USE_GPU = True  # GPU kullanımı
    CACHE_MODELS = True  # Modelleri cache'le
    MAX_AUDIO_LENGTH = 300  # Maksimum ses süresi (saniye)
    
    # File paths
    BASE_DIR = Path(__file__).parent.parent
    AUDIO_DIR = BASE_DIR / "audio_files"
    OUTPUT_DIR = BASE_DIR / "outputs"
    CACHE_DIR = BASE_DIR / "cache"
    
    # API Keys (set in environment variables)
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
    AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION")
    
    @classmethod
    def create_directories(cls):
        cls.AUDIO_DIR.mkdir(exist_ok=True)
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.CACHE_DIR.mkdir(exist_ok=True)