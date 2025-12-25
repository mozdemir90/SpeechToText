import pyaudio
import wave
import threading
import time
from datetime import datetime
from config.settings import Config

class AudioRecorder:
    def __init__(self):
        self.is_recording = False
        self.audio_data = []
        self.sample_rate = Config.SAMPLE_RATE
        self.chunk_size = Config.CHUNK_SIZE
        
    def start_recording(self, duration=None):
        """Start recording audio"""
        self.is_recording = True
        self.audio_data = []
        
        audio = pyaudio.PyAudio()
        
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        print("🎤 Kayıt başladı...")
        
        if duration:
            # Fixed duration recording
            for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
                if not self.is_recording:
                    break
                data = stream.read(self.chunk_size)
                self.audio_data.append(data)
        else:
            # Continuous recording
            while self.is_recording:
                data = stream.read(self.chunk_size)
                self.audio_data.append(data)
        
        stream.stop_stream()
        stream.close()
        audio.terminate()
        
        print("🛑 Kayıt durduruldu.")
        
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False
        
    def save_audio(self, filename=None):
        """Save recorded audio to file"""
        if not self.audio_data:
            print("❌ Kaydedilecek ses verisi yok!")
            return None
            
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"meeting_audio_{timestamp}.wav"
            
        filepath = Config.AUDIO_DIR / filename
        
        with wave.open(str(filepath), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(pyaudio.PyAudio().get_sample_size(pyaudio.paInt16))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self.audio_data))
            
        print(f"💾 Ses dosyası kaydedildi: {filepath}")
        return str(filepath)
    
    def record_meeting(self, duration=None):
        """Record a meeting session"""
        recording_thread = threading.Thread(
            target=self.start_recording, 
            args=(duration,)
        )
        recording_thread.start()
        
        # For continuous recording, wait for stop_recording() to be called
        # For fixed duration, wait for thread to complete
        if duration:
            recording_thread.join()
        else:
            # Wait until recording is stopped (max 1 hour timeout)
            timeout = 3600  # 1 hour max
            start_time = time.time()
            while self.is_recording and (time.time() - start_time) < timeout:
                time.sleep(0.1)
            
            if self.is_recording:
                print("⚠️ Kayıt zaman aşımına uğradı, durduruluyor...")
                self.stop_recording()
        
        # Wait a bit for thread to finish
        recording_thread.join(timeout=2)
        
        return self.save_audio()