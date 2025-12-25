import numpy as np
from sklearn.cluster import KMeans
import librosa
import torch
from speechbrain.inference import SpeakerRecognition
from speechbrain.inference import EncoderClassifier
import os
from resemblyzer import preprocess_wav, VoiceEncoder
import webrtcvad
import wave
import contextlib

class SpeakerDiarization:
    def __init__(self, n_speakers=None, method="librosa"):
        self.n_speakers = n_speakers
        self.method = method
        self.speechbrain_model = None
        self.resemblyzer_model = None
        self.vad = None
        
        if method == "speechbrain":
            self._load_speechbrain_model()
        elif method == "resemblyzer":
            self._load_resemblyzer_model()
    
    def _load_resemblyzer_model(self):
        """Load Resemblyzer model"""
        try:
            print("🤖 Resemblyzer modeli yükleniyor...")
            self.resemblyzer_model = VoiceEncoder()
            self.vad = webrtcvad.Vad(2)  # Agresif VAD
            print("✅ Resemblyzer modeli yüklendi!")
        except Exception as e:
            print(f"❌ Resemblyzer model yükleme hatası: {e}")
            self.resemblyzer_model = None
            self.vad = None
    
    def _load_speechbrain_model(self):
        """Load SpeechBrain speaker recognition model"""
        try:
            print("🤖 SpeechBrain speaker modeli yükleniyor...")
            # Speaker recognition modeli
            self.speechbrain_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="cache/speechbrain/spkrec-ecapa-voxceleb"
            )
            print("✅ SpeechBrain speaker modeli yüklendi!")
        except Exception as e:
            print(f"❌ SpeechBrain model yükleme hatası: {e}")
            print("⚠️  Librosa metoduna geçiliyor...")
            self.method = "librosa"
            self.speechbrain_model = None
    
    def extract_features_resemblyzer(self, audio_file, segments):
        """Extract speaker embeddings using Resemblyzer + VAD"""
        try:
            print("🎯 Resemblyzer + VAD ile konuşmacı özellikleri çıkarılıyor...")
            
            # Audio yükle
            wav, sr = librosa.load(audio_file, sr=16000)  # Resemblyzer 16kHz bekler
            
            # VAD ile ses aktivitesi tespit et
            vad_segments = self._detect_voice_activity(wav, sr)
            
            embeddings = []
            valid_segments = []
            
            for segment in segments:
                start_sample = int(segment["start"] * sr)
                end_sample = int(segment["end"] * sr)
                
                if end_sample > start_sample and (end_sample - start_sample) > sr * 0.5:  # En az 0.5 saniye
                    segment_audio = wav[start_sample:end_sample]
                    
                    # VAD kontrolü
                    if self._has_voice_activity(segment_audio, sr):
                        try:
                            # Resemblyzer embedding çıkar
                            embedding = self.resemblyzer_model.embed_utterance(segment_audio)
                            embeddings.append(embedding)
                            valid_segments.append(segment)
                            
                        except Exception as e:
                            print(f"⚠️  Segment embedding hatası: {e}")
                            continue
            
            print(f"✅ {len(embeddings)} segment için embedding çıkarıldı!")
            return np.array(embeddings), valid_segments
            
        except Exception as e:
            print(f"❌ Resemblyzer özellik çıkarma hatası: {e}")
            return None, []
    
    def _detect_voice_activity(self, wav, sr):
        """Detect voice activity using WebRTC VAD"""
        try:
            # 16-bit PCM'e çevir
            wav_int16 = (wav * 32767).astype(np.int16)
            
            # Frame boyutu (30ms)
            frame_duration = 30  # ms
            frame_size = int(sr * frame_duration / 1000)
            
            vad_segments = []
            for i in range(0, len(wav_int16) - frame_size, frame_size):
                frame = wav_int16[i:i + frame_size]
                if len(frame) == frame_size:
                    is_speech = self.vad.is_speech(frame.tobytes(), sr)
                    if is_speech:
                        vad_segments.append((i / sr, (i + frame_size) / sr))
            
            return vad_segments
            
        except Exception as e:
            print(f"⚠️  VAD hatası: {e}")
            return []
    
    def _has_voice_activity(self, audio_segment, sr):
        """Check if audio segment has voice activity"""
        try:
            # 16-bit PCM'e çevir
            audio_int16 = (audio_segment * 32767).astype(np.int16)
            
            # Frame boyutu (30ms)
            frame_duration = 30  # ms
            frame_size = int(sr * frame_duration / 1000)
            
            speech_frames = 0
            total_frames = 0
            
            for i in range(0, len(audio_int16) - frame_size, frame_size):
                frame = audio_int16[i:i + frame_size]
                if len(frame) == frame_size:
                    is_speech = self.vad.is_speech(frame.tobytes(), sr)
                    if is_speech:
                        speech_frames += 1
                    total_frames += 1
            
            # %30'dan fazla ses aktivitesi varsa kabul et
            return total_frames > 0 and (speech_frames / total_frames) > 0.3
            
        except Exception as e:
            print(f"⚠️  VAD kontrol hatası: {e}")
            return True  # Hata durumunda kabul et
    
    def extract_features_speechbrain(self, audio_file, segments):
        """Extract speaker embeddings using SpeechBrain"""
        try:
            print("🎯 SpeechBrain ile konuşmacı özellikleri çıkarılıyor...")
            
            # Audio yükle
            y, sr = librosa.load(audio_file)
            
            embeddings = []
            valid_segments = []
            
            # Eğer tek segment varsa, onu böl
            if len(segments) == 1:
                segment = segments[0]
                duration = segment["end"] - segment["start"]
                
                if duration > 10:  # 10 saniyeden uzunsa böl
                    print("📊 Tek segment bölünüyor...")
                    num_parts = min(3, int(duration / 5))  # 5 saniyelik parçalar
                    
                    for i in range(num_parts):
                        part_start = segment["start"] + (i * duration / num_parts)
                        part_end = segment["start"] + ((i + 1) * duration / num_parts)
                        
                        start_sample = int(part_start * sr)
                        end_sample = int(part_end * sr)
                        
                        if end_sample > start_sample:
                            segment_audio = y[start_sample:end_sample]
                            
                            # Geçici dosya oluştur
                            temp_file = f"temp_segment_{len(embeddings)}.wav"
                            librosa.output.write_wav(temp_file, segment_audio, sr)
                            
                            try:
                                # SpeechBrain embedding çıkar
                                embedding = self.speechbrain_model.encode_batch([temp_file])
                                embeddings.append(embedding.squeeze().cpu().numpy())
                                
                                # Yeni segment oluştur
                                new_segment = segment.copy()
                                new_segment["start"] = part_start
                                new_segment["end"] = part_end
                                new_segment["text"] = segment["text"]  # Aynı metin
                                valid_segments.append(new_segment)
                                
                                # Geçici dosyayı sil
                                os.remove(temp_file)
                                
                            except Exception as e:
                                print(f"⚠️  Segment embedding hatası: {e}")
                                if os.path.exists(temp_file):
                                    os.remove(temp_file)
                                continue
                else:
                    # Kısa segment için normal işlem
                    for segment in segments:
                        start_sample = int(segment["start"] * sr)
                        end_sample = int(segment["end"] * sr)
                        
                        if end_sample > start_sample and (end_sample - start_sample) > sr * 0.2:
                            segment_audio = y[start_sample:end_sample]
                            
                            temp_file = f"temp_segment_{len(embeddings)}.wav"
                            librosa.output.write_wav(temp_file, segment_audio, sr)
                            
                            try:
                                embedding = self.speechbrain_model.encode_batch([temp_file])
                                embeddings.append(embedding.squeeze().cpu().numpy())
                                valid_segments.append(segment)
                                os.remove(temp_file)
                                
                            except Exception as e:
                                print(f"⚠️  Segment embedding hatası: {e}")
                                if os.path.exists(temp_file):
                                    os.remove(temp_file)
                                continue
            else:
                # Normal işlem
                for segment in segments:
                    start_sample = int(segment["start"] * sr)
                    end_sample = int(segment["end"] * sr)
                    
                    if end_sample > start_sample and (end_sample - start_sample) > sr * 0.2:
                        segment_audio = y[start_sample:end_sample]
                        
                        temp_file = f"temp_segment_{len(embeddings)}.wav"
                        librosa.output.write_wav(temp_file, segment_audio, sr)
                        
                        try:
                            embedding = self.speechbrain_model.encode_batch([temp_file])
                            embeddings.append(embedding.squeeze().cpu().numpy())
                            valid_segments.append(segment)
                            os.remove(temp_file)
                            
                        except Exception as e:
                            print(f"⚠️  Segment embedding hatası: {e}")
                            if os.path.exists(temp_file):
                                os.remove(temp_file)
                            continue
            
            print(f"✅ {len(embeddings)} segment için embedding çıkarıldı!")
            return np.array(embeddings), valid_segments
            
        except Exception as e:
            print(f"❌ SpeechBrain özellik çıkarma hatası: {e}")
            return None, []
    
    def extract_features(self, audio_file, segments):
        """Extract audio features for speaker identification"""
        if self.method == "resemblyzer":
            return self.extract_features_resemblyzer(audio_file, segments)
        elif self.method == "speechbrain":
            return self.extract_features_speechbrain(audio_file, segments)
        
        # Librosa method (mevcut)
        try:
            y, sr = librosa.load(audio_file)
            features = []
            
            for segment in segments:
                start_sample = int(segment["start"] * sr)
                end_sample = int(segment["end"] * sr)
                
                if end_sample > start_sample:
                    segment_audio = y[start_sample:end_sample]
                    
                    # Extract MFCC features
                    mfccs = librosa.feature.mfcc(y=segment_audio, sr=sr, n_mfcc=13)
                    mfcc_mean = np.mean(mfccs, axis=1)
                    
                    # Extract spectral features
                    spectral_centroids = librosa.feature.spectral_centroid(y=segment_audio, sr=sr)
                    spectral_mean = np.mean(spectral_centroids)
                    
                    # Extract additional features
                    spectral_rolloff = librosa.feature.spectral_rolloff(y=segment_audio, sr=sr)
                    rolloff_mean = np.mean(spectral_rolloff)
                    
                    # Zero crossing rate
                    zcr = librosa.feature.zero_crossing_rate(segment_audio)
                    zcr_mean = np.mean(zcr)
                    
                    # Combine features
                    feature_vector = np.concatenate([mfcc_mean, [spectral_mean, rolloff_mean, zcr_mean]])
                    features.append(feature_vector)
                else:
                    # If segment is too short, use zeros
                    features.append(np.zeros(17))
                    
            return np.array(features), segments
        except Exception as e:
            print(f"❌ Özellik çıkarma hatası: {e}")
            return None, []
    
    def identify_speakers(self, audio_file, segments):
        """Identify speakers using clustering"""
        if not segments:
            return segments
        
        if self.method == "resemblyzer":
            features, valid_segments = self.extract_features_resemblyzer(audio_file, segments)
        elif self.method == "speechbrain":
            features, valid_segments = self.extract_features_speechbrain(audio_file, segments)
        else:
            features, valid_segments = self.extract_features(audio_file, segments)
        
        if features is None or len(features) == 0:
            return segments
        
        # Determine number of speakers automatically
        audio_duration = max(seg["end"] for seg in segments)
        
        # Akıllı konuşmacı sayısı tahmini
        if len(features) >= 2:
            # Birden fazla segment varsa, segment sayısına göre tahmin et
            n_speakers = min(8, max(2, len(features)))
        elif audio_duration > 60:
            # Uzun ses (1+ dakika) için 2-3 konuşmacı varsay
            n_speakers = min(3, max(2, int(audio_duration / 45)))
        elif audio_duration > 30:
            # Orta uzunluk (30+ saniye) için 2 konuşmacı varsay
            n_speakers = 2
        else:
            # Kısa ses için 1 konuşmacı
            n_speakers = 1
        
        print(f"🤖 Otomatik konuşmacı sayısı tahmini: {n_speakers} (süre: {audio_duration:.1f}s)")
        
        try:
            # Perform clustering
            kmeans = KMeans(n_clusters=n_speakers, random_state=42, n_init=10)
            speaker_labels = kmeans.fit_predict(features)
            
            # Assign speaker labels
            for i, segment in enumerate(valid_segments):
                segment["speaker"] = f"Konuşmacı_{speaker_labels[i] + 1}"
            
            # Geçersiz segmentler için varsayılan atama
            for segment in segments:
                if segment not in valid_segments:
                    segment["speaker"] = "Konuşmacı_1"
                
            print(f"✅ {n_speakers} konuşmacı tespit edildi! ({self.method} metodu)")
            return segments
            
        except Exception as e:
            print(f"❌ Konuşmacı tespiti hatası: {e}")
            return segments
    
    def group_by_speaker(self, segments):
        """Group segments by speaker"""
        speaker_groups = {}
        
        for segment in segments:
            speaker = segment["speaker"]
            if speaker not in speaker_groups:
                speaker_groups[speaker] = []
            speaker_groups[speaker].append(segment)
            
        return speaker_groups
    
    def get_method_info(self):
        """Get information about the current method"""
        return {
            "method": self.method,
            "model_loaded": self.speechbrain_model is not None or self.resemblyzer_model is not None,
            "n_speakers": self.n_speakers
        }