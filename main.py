#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
from pathlib import Path
import argparse
from datetime import datetime

# Add modules to path
sys.path.append(str(Path(__file__).parent))

from modules.audio_recorder import AudioRecorder
from modules.speech_to_text import SpeechToText
from modules.speaker_diarization import SpeakerDiarization
from modules.text_summarization import TextSummarizer
from modules.text_preprocessor import TextProcessor
from config.settings import Config

class MeetingSummarizer:
    def __init__(self):
        """Initialize the meeting summarizer application"""
        print("🚀 Türkçe Toplantı Özetleyici başlatılıyor...")
        
        # Create necessary directories
        Config.create_directories()
        
        # Initialize modules
        self.audio_recorder = AudioRecorder()
        self.speech_to_text = SpeechToText(method="whisper")
        self.speaker_diarization = SpeakerDiarization(method="librosa")
        self.text_summarizer = TextSummarizer()
        self.text_processor = TextProcessor()
        
        print("✅ Tüm modüller başarıyla yüklendi!\n")
    
    def record_and_process(self, duration=None):
        """Record audio and process it"""
        print("📋 TOPLANTI KAYDI VE İŞLEME SÜRECİ")
        print("=" * 40)
        
        # Step 1: Record audio
        print("\n1️⃣ Ses kaydı başlıyor...")
        audio_file = self.audio_recorder.record_meeting(duration)
        
        if not audio_file:
            print("❌ Ses kaydı başarısız!")
            return None
        
        return self.process_audio_file(audio_file)
    
    def process_audio_file(self, audio_file):
        """Process an existing audio file"""
        print(f"\n📋 SES DOSYASI İŞLENİYOR: {audio_file}")
        print("=" * 50)
        
        # Step 2: Speech to text
        print("\n2️⃣ Konuşma metne dönüştürülüyor...")
        transcription_result = self.speech_to_text.transcribe(audio_file)
        
        if not transcription_result:
            print("❌ Transkripsiyon başarısız!")
            return None
        
        print(f"✅ Transkripsiyon tamamlandı! ({len(transcription_result['text'])} karakter)")
        
        # Step 3: Process segments
        print("\n3️⃣ Konuşma segmentleri işleniyor...")
        segments = self.speech_to_text.process_segments(transcription_result)
        print(f"✅ {len(segments)} segment işlendi!")
        
        # Step 4: Speaker diarization (otomatik)
        print("\n4️⃣ Konuşmacılar otomatik tespit ediliyor...")
        segments_with_speakers = self.speaker_diarization.identify_speakers(audio_file, segments)
        speaker_groups = self.speaker_diarization.group_by_speaker(segments_with_speakers)
        
        print(f"✅ {len(speaker_groups)} konuşmacı gruplandırıldı!")
        
        # Step 5: Text summarization
        print("\n5️⃣ Metin özetleniyor...")
        meeting_summary = self.text_summarizer.summarize_meeting(speaker_groups)
        print("✅ Özet oluşturuldu!")
        
        # Step 6: Format and save results
        print("\n6️⃣ Sonuçlar hazırlanıyor...")
        
        # Calculate audio duration
        import librosa
        try:
            y, sr = librosa.load(audio_file)
            audio_duration = len(y) / sr
        except:
            audio_duration = 0
        
        # Prepare results
        results = {
            "metadata": {
                "tarih": datetime.now().isoformat(),
                "ses_dosyasi": audio_file,
                "toplam_sure": audio_duration,
                "konusmaci_sayisi": len(speaker_groups)
            },
            "transcript": self.text_processor.format_transcript(segments_with_speakers),
            "summary": meeting_summary,
            "segments": segments_with_speakers,
            "stats": self.text_processor.generate_statistics(segments_with_speakers, audio_duration)
        }
        
        # Save results
        json_file, txt_file = self.text_processor.save_results(results)
        
        print("\n✅ İşlem tamamlandı!")
        self.print_summary(results)
        
        return results
    
    def print_summary(self, results):
        """Print a quick summary to console"""
        print("\n" + "=" * 50)
        print("📊 HIZLI ÖZET")
        print("=" * 50)
        
        # Basic info
        metadata = results.get("metadata", {})
        print(f"📅 Tarih: {metadata.get('tarih', 'Bilinmiyor')[:19]}")
        print(f"⏱️  Süre: {int(metadata.get('toplam_sure', 0) // 60)}:{int(metadata.get('toplam_sure', 0) % 60):02d}")
        print(f"👥 Konuşmacı: {metadata.get('konusmaci_sayisi', 0)}")
        
        # General summary
        general_summary = results.get("summary", {}).get("genel_ozet", "")
        if general_summary:
            print(f"\n📝 Genel Özet:")
            print(f"   {general_summary[:200]}{'...' if len(general_summary) > 200 else ''}")
        
        # Speaker summaries
        speaker_summaries = results.get("summary", {}).get("konusmaci_ozetleri", {})
        if speaker_summaries:
            print(f"\n👥 Konuşmacı Özetleri:")
            for speaker, summary in speaker_summaries.items():
                print(f"   {speaker}: {summary[:100]}{'...' if len(summary) > 100 else ''}")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description="Türkçe Toplantı Ses Kayıt ve Özetleme Uygulaması",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Kullanım Örnekleri:
  python main.py --record                           # Canlı kayıt yap ve işle
  python main.py --record --duration 300           # 5 dakika kayıt yap
  python main.py --file meeting.wav                # Mevcut dosyayı işle
  python main.py --file meeting.wav --speakers 3   # 3 konuşmacı belirt
        """
    )
    
    parser.add_argument('--record', action='store_true', 
                       help='Canlı ses kaydı yap')
    parser.add_argument('--file', type=str, 
                       help='İşlenecek ses dosyası yolu')
    parser.add_argument('--duration', type=int, 
                       help='Kayıt süresi (saniye, 0=sürekli)')
    # parser.add_argument('--speakers', type=int, 
    #                    help='Beklenen konuşmacı sayısı')  # Otomatik tespit ediliyor
    parser.add_argument('--method', choices=['whisper', 'vosk', 'google', 'hybrid'], 
                       default='hybrid', help='Transkripsiyon yöntemi (whisper: yerel, vosk: hızlı, google: bulut, hybrid: hibrit)')
    parser.add_argument('--diarization', choices=['librosa', 'speechbrain', 'resemblyzer'], 
                       default='librosa', help='Konuşmacı tespit yöntemi (librosa: hızlı, speechbrain: gelişmiş, resemblyzer: en iyi)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.record and not args.file:
        parser.print_help()
        print("\n❌ Hata: --record veya --file parametresi gerekli!")
        sys.exit(1)
    
    if args.file and not Path(args.file).exists():
        print(f"❌ Hata: Ses dosyası bulunamadı: {args.file}")
        sys.exit(1)
    
    try:
        # Initialize application
        app = MeetingSummarizer()
        
        # Method kontrolü ve güncelleme
        if args.method == 'hybrid':
            print("🔄 Hibrit mod: Google önce denenir, başarısızsa Whisper kullanılır")
            app.speech_to_text = SpeechToText(method='hybrid')
        elif args.method == 'vosk':
            print("⚡ VOSK kullanılıyor (çok hızlı, yerel)")
            app.speech_to_text = SpeechToText(method='vosk')
        elif args.method == 'google':
            print("☁️  Google Speech Recognition kullanılıyor (internet gerekli)")
            app.speech_to_text = SpeechToText(method='google')
        else:
            print("💻 Whisper kullanılıyor (tamamen yerel)")
            app.speech_to_text = SpeechToText(method='whisper')
        
        # Diarization method kontrolü
        if args.diarization == 'resemblyzer':
            print("🎯 Resemblyzer + VAD konuşmacı tespiti kullanılıyor (en iyi)")
            app.speaker_diarization = SpeakerDiarization(method='resemblyzer')
        elif args.diarization == 'speechbrain':
            print("🧠 SpeechBrain konuşmacı tespiti kullanılıyor (gelişmiş)")
            app.speaker_diarization = SpeakerDiarization(method='speechbrain')
        else:
            print("📊 Librosa konuşmacı tespiti kullanılıyor (hızlı)")
            app.speaker_diarization = SpeakerDiarization(method='librosa')
        
        # Process based on arguments
        if args.record:
            # Record and process
            results = app.record_and_process(
                duration=args.duration
            )
        else:
            # Process existing file
            results = app.process_audio_file(
                args.file
            )
        
        if results:
            print(f"\n🎉 İşlem başarıyla tamamlandı!")
        else:
            print(f"\n❌ İşlem başarısız!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print(f"\n⏹️  İşlem kullanıcı tarafından durduruldu.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Beklenmeyen hata: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()