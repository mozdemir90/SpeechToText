import whisper
import torch
import numpy as np
from pathlib import Path
import os
import speech_recognition as sr
from config.settings import Config
import json
from vosk import Model, KaldiRecognizer
import wave

class SpeechToText:
    def __init__(self, method="whisper"):
        self.method = method
        self.whisper_model = None
        self.model_loaded = False
        self.recognizer = sr.Recognizer()
        self.vosk_model = None
        
        if method == "whisper":
            self._load_whisper_model()
        elif method == "vosk":
            self._load_vosk_model()
        elif method == "hybrid":
            self._load_whisper_model()
    
    def _load_vosk_model(self):
        """Load VOSK model"""
        try:
            print("🤖 VOSK modeli yükleniyor...")
            # Try relative path first, then absolute path from config
            model_path = "vosk-model-small-tr-0.3"
            if not os.path.exists(model_path):
                # Try from base directory
                base_dir = Config.BASE_DIR if hasattr(Config, 'BASE_DIR') else Path(__file__).parent.parent
                model_path = base_dir / "vosk-model-small-tr-0.3"
                if not os.path.exists(str(model_path)):
                    print(f"❌ VOSK modeli bulunamadı! Aranan path: {model_path}")
                    print("   Lütfen modeli proje dizinine indirin.")
                    return
            
            self.vosk_model = Model(str(model_path))
            print(f"✅ VOSK modeli yüklendi! ({model_path})")
            
        except Exception as e:
            print(f"❌ VOSK model yükleme hatası: {e}")
            import traceback
            traceback.print_exc()
            self.vosk_model = None
    
    def _load_whisper_model(self):
        """Load Whisper model with caching"""
        if self.model_loaded:
            return
            
        try:
            print("🤖 Whisper modeli yükleniyor...")
            
            # Model cache kontrolü
            cache_dir = Config.CACHE_DIR
            model_name = Config.WHISPER_MODEL
            
            # GPU kullanılabilirse kullan
            if torch.cuda.is_available() and Config.USE_GPU:
                print("🚀 GPU kullanılıyor...")
                self.device = "cuda"
            else:
                print("💻 CPU kullanılıyor...")
                self.device = "cpu"
            
            # Model yükle (cache otomatik yönetilir)
            self.whisper_model = whisper.load_model(model_name, download_root=str(cache_dir))
            self.model_loaded = True
            
            print(f"✅ Whisper modeli yüklendi! ({model_name})")
            print(f"📁 Cache: {cache_dir}")
            
        except Exception as e:
            print(f"❌ Whisper model yükleme hatası: {e}")
            self.whisper_model = None
    
    def transcribe_with_vosk(self, audio_file):
        """Transcribe audio using VOSK"""
        if not self.vosk_model:
            print("❌ VOSK modeli yüklenemedi!")
            return None
            
        try:
            print("🎯 VOSK ile transkripsiyon başlıyor...")
            print(f"📁 Dosya: {Path(audio_file).name}")
            
            # Audio dosyasını aç ve format kontrolü yap
            wf = wave.open(audio_file, "rb")
            
            # Ses formatını kontrol et
            print(f"📊 Ses formatı: {wf.getnchannels()} kanal, {wf.getsampwidth()} byte, {wf.getframerate()} Hz")
            
            # Eğer stereo ise mono'ya çevir
            if wf.getnchannels() == 2:
                print("🔄 Stereo ses mono'ya çevriliyor...")
                import numpy as np
                import soundfile as sf
                
                # Ses dosyasını oku
                data, samplerate = sf.read(audio_file)
                # Stereo'yu mono'ya çevir
                if len(data.shape) > 1:
                    data = data.mean(axis=1)
                
                # Geçici mono dosya oluştur
                temp_mono = "temp_mono.wav"
                sf.write(temp_mono, data, samplerate, subtype='PCM_16')
                wf.close()
                wf = wave.open(temp_mono, "rb")
            
            # Recognizer oluştur
            rec = KaldiRecognizer(self.vosk_model, wf.getframerate())
            rec.SetWords(True)  # Kelime sınırları için
            
            # Transkripsiyon
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    if result.get("text", "").strip():
                        results.append(result)
            
            # Son sonucu al
            final_result = json.loads(rec.FinalResult())
            if final_result.get("text", "").strip():
                results.append(final_result)
            
            wf.close()
            
            # Geçici dosyayı sil
            if os.path.exists("temp_mono.wav"):
                os.remove("temp_mono.wav")
            
            # Sonuçları birleştir
            full_text = " ".join([r.get("text", "") for r in results])
            
            # Segment bilgilerini çıkar
            segments = []
            current_time = 0
            
            for result in results:
                if "result" in result:
                    for word_info in result["result"]:
                        start = word_info.get("start", current_time)
                        end = word_info.get("end", start + 0.5)
                        
                        segments.append({
                            "start": start,
                            "end": end,
                            "text": word_info.get("word", "")
                        })
                        current_time = end
            
            transcription_data = {
                "text": full_text.strip(),
                "segments": segments,
                "language": "tr",
                "confidence": 85.0,  # VOSK genelde yüksek güven verir
                "method": "vosk"
            }
            
            print(f"✅ VOSK transkripsiyon tamamlandı! ({len(transcription_data['text'])} karakter)")
            print(f"📊 Güven: {transcription_data['confidence']:.2f}%")
            
            return transcription_data
            
        except Exception as e:
            print(f"❌ VOSK transkripsiyon hatası: {e}")
            return None
    
    def transcribe_with_whisper(self, audio_file):
        """Transcribe audio using OpenAI Whisper (Local Processing)"""
        if not self.whisper_model:
            print("❌ Whisper modeli yüklenemedi!")
            return None
            
        try:
            print("🎯 Whisper ile transkripsiyon başlıyor...")
            print(f"📁 Dosya: {Path(audio_file).name}")
            
            # Whisper transkripsiyonu - optimize edilmiş
            result = self.whisper_model.transcribe(
                audio_file,
                language="tr",  # Türkçe
                task="transcribe",
                fp16=False,  # CPU için FP32 kullan
                verbose=False,  # Gereksiz çıktıları kapat
                condition_on_previous_text=False,  # Hız için
                temperature=0.0,  # Deterministik sonuçlar
                compression_ratio_threshold=2.4,  # Sıkıştırma oranı
                logprob_threshold=-1.0,  # Log probability eşiği
                no_speech_threshold=0.6  # Sessizlik eşiği
            )
            
            # Sonuçları işle
            transcription_data = {
                "text": result["text"].strip(),
                "segments": result.get("segments", []),
                "language": result.get("language", "tr"),
                "confidence": self._calculate_confidence(result.get("segments", [])),
                "method": "whisper"
            }
            
            print(f"✅ Transkripsiyon tamamlandı! ({len(transcription_data['text'])} karakter)")
            print(f"📊 Güven: {transcription_data['confidence']:.2f}%")
            
            return transcription_data
            
        except Exception as e:
            print(f"❌ Whisper transkripsiyon hatası: {e}")
            return None
    
    def transcribe_with_google(self, audio_file):
        """Transcribe audio using Google Speech Recognition"""
        try:
            print("🎯 Google Speech Recognition ile transkripsiyon başlıyor...")
            print(f"📁 Dosya: {Path(audio_file).name}")
            
            with sr.AudioFile(audio_file) as source:
                audio = self.recognizer.record(source)
                
            # Google Speech Recognition for Turkish
            text = self.recognizer.recognize_google(audio, language="tr-TR")
            
            transcription_data = {
                "text": text.strip(),
                "segments": [{"text": text, "start": 0, "end": 0}],
                "language": "tr",
                "confidence": 85.0,  # Google genelde yüksek güven verir
                "method": "google"
            }
            
            print(f"✅ Google transkripsiyon tamamlandı! ({len(transcription_data['text'])} karakter)")
            print(f"📊 Güven: {transcription_data['confidence']:.2f}%")
            
            return transcription_data
            
        except sr.UnknownValueError:
            print("❌ Google: Ses anlaşılamadı")
            return None
        except sr.RequestError as e:
            print(f"❌ Google servis hatası: {e}")
            return None
        except Exception as e:
            print(f"❌ Google transkripsiyon hatası: {e}")
            return None
    
    def transcribe_hybrid(self, audio_file):
        """Hybrid transcription: Try Google first, fallback to Whisper"""
        print("🔄 Hibrit transkripsiyon başlıyor...")
        
        # Önce Google'ı dene (daha iyi Türkçe)
        google_result = self.transcribe_with_google(audio_file)
        
        if google_result and len(google_result["text"]) > 10:
            print("✅ Google başarılı, kullanılıyor...")
            return google_result
        
        # Google başarısızsa Whisper'a geç
        print("⚠️ Google başarısız, Whisper kullanılıyor...")
        whisper_result = self.transcribe_with_whisper(audio_file)
        
        if whisper_result:
            return whisper_result
        
        # Her ikisi de başarısızsa
        print("❌ Her iki yöntem de başarısız!")
        return None
    
    def _calculate_confidence(self, segments):
        """Calculate average confidence from segments"""
        if not segments:
            return 0.0
        
        confidences = []
        for segment in segments:
            if "avg_logprob" in segment:
                # Log probability'yi confidence'a çevir
                confidence = np.exp(segment["avg_logprob"]) * 100
                confidences.append(confidence)
        
        return np.mean(confidences) if confidences else 0.0
    
    def transcribe(self, audio_file):
        """Main transcription method"""
        print(f"📝 Transkripsiyon başlıyor: {Path(audio_file).name}")
        
        if self.method == "whisper":
            return self.transcribe_with_whisper(audio_file)
        elif self.method == "vosk":
            return self.transcribe_with_vosk(audio_file)
        elif self.method == "google":
            return self.transcribe_with_google(audio_file)
        elif self.method == "hybrid":
            return self.transcribe_hybrid(audio_file)
        else:
            print("⚠️ Bilinmeyen method, Whisper kullanılıyor...")
            return self.transcribe_with_whisper(audio_file)
    
    def process_segments(self, transcription_result):
        """Process transcription segments for speaker identification"""
        if not transcription_result:
            return []
            
        segments = transcription_result.get("segments", [])
        processed_segments = []
        
        for i, segment in enumerate(segments):
            # Segment bilgilerini işle
            processed_segment = {
                "id": i,
                "start": segment.get("start", 0),
                "end": segment.get("end", 0),
                "text": segment.get("text", "").strip(),
                "confidence": np.exp(segment.get("avg_logprob", 0)) * 100 if "avg_logprob" in segment else 0,
                "speaker": f"Konuşmacı_{i % 3 + 1}"  # Basit konuşmacı ataması
            }
            
            # Boş segmentleri filtrele
            if processed_segment["text"]:
                processed_segments.append(processed_segment)
        
        print(f"✅ {len(processed_segments)} segment işlendi!")
        return processed_segments
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if self.whisper_model:
            return {
                "model": Config.WHISPER_MODEL,
                "device": self.device,
                "parameters": sum(p.numel() for p in self.whisper_model.parameters()),
                "cached": self.model_loaded,
                "method": self.method
            }
        elif self.vosk_model:
            return {
                "model": "vosk-small-tr",
                "method": self.method
            }
        return None