import json
from datetime import datetime
from pathlib import Path
from config.settings import Config

class TextProcessor:
    def __init__(self):
        pass
    
    def format_transcript(self, segments):
        """Format transcript with timestamps and speakers"""
        formatted_text = []
        
        for segment in segments:
            start_time = self.format_time(segment.get("start", 0))
            speaker = segment.get("speaker", "Bilinmeyen")
            text = segment.get("text", "").strip()
            
            if text:
                formatted_text.append(f"[{start_time}] {speaker}: {text}")
        
        return "\n".join(formatted_text)
    
    def format_time(self, seconds):
        """Format seconds to MM:SS format"""
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def save_results(self, results, filename=None):
        """Save results to files"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"meeting_results_{timestamp}"
        
        # Save as JSON
        json_path = Config.OUTPUT_DIR / f"{filename}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Save as text
        txt_path = Config.OUTPUT_DIR / f"{filename}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(self.format_results_as_text(results))
        
        print(f"💾 Sonuçlar kaydedildi:")
        print(f"   📄 JSON: {json_path}")
        print(f"   📄 TXT: {txt_path}")
        
        return str(json_path), str(txt_path)
    
    def format_results_as_text(self, results):
        
        """Format results as readable text"""
        output = []
        output.append("=" * 50)
        output.append("TOPLANTI ÖZETİ")
        output.append("=" * 50)
        output.append(f"Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
        output.append("")
        
        # General summary
        if results.get("summary", {}).get("genel_ozet"):
            output.append("GENEL ÖZET:")
            output.append("-" * 20)
            output.append(results["summary"]["genel_ozet"])
            output.append("")
        
        # Speaker summaries
        if results.get("summary", {}).get("konusmaci_ozetleri"):
            output.append("KONUŞMACI ÖZETLERİ:")
            output.append("-" * 20)
            for speaker, summary in results["summary"]["konusmaci_ozetleri"].items():
                output.append(f"{speaker}:")
                output.append(f"  {summary}")
                output.append("")
        
        # Key points
        if results.get("summary", {}).get("anahtar_noktalar"):
            output.append("ANAHTAR NOKTALAR:")
            output.append("-" * 20)
            for i, point in enumerate(results["summary"]["anahtar_noktalar"], 1):
                output.append(f"{i}. {point}")
            output.append("")
        
        # Full transcript
        if results.get("transcript"):
            output.append("DETAYLI TRANSKRİPSİYON:")
            output.append("-" * 30)
            output.append(results["transcript"])
            output.append("")
        
        # Statistics
        if results.get("stats"):
            output.append("İSTATİSTİKLER:")
            output.append("-" * 15)
            for key, value in results["stats"].items():
                output.append(f"{key}: {value}")
        
        return "\n".join(output)
    
    def generate_statistics(self, segments, audio_duration=0):
        """Generate meeting statistics"""
        if not segments:
            return {}
        
        stats = {
            "Toplam Süre": f"{int(audio_duration // 60)}:{int(audio_duration % 60):02d}",
            "Toplam Konuşma Segmenti": len(segments),
            "Toplam Kelime Sayısı": sum(len(seg.get("text", "").split()) for seg in segments)
        }
        
        # Speaker statistics
        speaker_stats = {}
        for segment in segments:
            speaker = segment.get("speaker", "Bilinmeyen")
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {"segments": 0, "words": 0, "time": 0}
            
            speaker_stats[speaker]["segments"] += 1
            speaker_stats[speaker]["words"] += len(segment.get("text", "").split())
            speaker_stats[speaker]["time"] += segment.get("end", 0) - segment.get("start", 0)
        
        for speaker, data in speaker_stats.items():
            stats[f"{speaker} - Konuşma Süresi"] = f"{int(data['time'] // 60)}:{int(data['time'] % 60):02d}"
            stats[f"{speaker} - Kelime Sayısı"] = data["words"]
        
        return stats