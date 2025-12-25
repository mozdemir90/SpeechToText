import nltk
from nltk.tokenize import sent_tokenize
import re
import numpy as np
from collections import Counter

class TextSummarizer:
    def __init__(self):
        self.setup_nltk()
        self.setup_models()
    
    def setup_nltk(self):
        """Setup NLTK for Turkish"""
        try:
            nltk.download('punkt', quiet=True)
        except:
            pass
    
    def setup_models(self):
        """Setup summarization models - Türkçe için optimize edilmiş"""
        try:
            print("🤖 Türkçe özetleme sistemi yükleniyor...")
            # Akıllı Türkçe özetleme
            self.use_extractive = True
            print("✅ Türkçe özetleme sistemi yüklendi!")
        except Exception as e:
            print(f"❌ Model yükleme hatası: {e}")
            self.use_extractive = True
    
    def clean_text(self, text):
        """Clean and preprocess Turkish text"""
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        # Keep only Turkish characters and basic punctuation
        text = re.sub(r'[^a-zA-ZçğıöşüÇĞIİÖŞÜ\s\.,!?;:\-()]', '', text, flags=re.UNICODE)
        return text.strip()
    
    def is_meaningful_sentence(self, sentence):
        """Check if sentence is meaningful"""
        words = sentence.split()
        
        # Too short sentences
        if len(words) < 3:
            return False
        
        # Check for meaningful content
        meaningful_words = [
            'kabul', 'onay', 'süreç', 'karar', 'yasak', 'giriş', 'göster',
            'işlem', 'sistem', 'proje', 'çalışma', 'toplantı', 'görüşme',
            'plan', 'amaç', 'hedef', 'strateji', 'çözüm', 'problem', 'sorun',
            'başarı', 'gelişim', 'ilerleme', 'müzakere', 'anlaşma', 'sözleşme',
            'görev', 'sorumluluk', 'takım', 'ekip', 'birlikte', 'ortak',
            'paylaş', 'bilgi', 'veri', 'rapor', 'sunum', 'analiz', 'değerlendirme',
            'görüş', 'fikir', 'öneri', 'teklif', 'düşünce', 'yorum', 'eleştiri'
        ]
        
        sentence_lower = sentence.lower()
        meaningful_count = sum(1 for word in meaningful_words if word in sentence_lower)
        
        # At least 1 meaningful word or longer sentence
        return meaningful_count > 0 or len(words) > 5
    
    def create_smart_summary(self, text):
        """Create smart summary by combining meaningful sentences"""
        if not text.strip():
            return ""
        
        cleaned_text = self.clean_text(text)
        sentences = sent_tokenize(cleaned_text, language='turkish')
        
        # Filter meaningful sentences
        meaningful_sentences = [s for s in sentences if self.is_meaningful_sentence(s)]
        
        if not meaningful_sentences:
            # If no meaningful sentences, return original
            return cleaned_text
        
        # Score sentences
        scored_sentences = []
        for i, sentence in enumerate(meaningful_sentences):
            score = self._calculate_sentence_score(sentence, i, len(meaningful_sentences))
            scored_sentences.append((score, sentence))
        
        # Get top sentences (more sentences for longer summaries)
        scored_sentences.sort(reverse=True)
        num_sentences = min(5, len(scored_sentences))  # Up to 5 sentences
        top_sentences = [sent[1] for sent in scored_sentences[:num_sentences]]
        
        # Sort by original order
        original_order = []
        for sentence in meaningful_sentences:
            if sentence in top_sentences:
                original_order.append(sentence)
        
        summary = " ".join(original_order)
        
        # If summary is too short, add more context
        if len(summary.split()) < 8 and len(sentences) > 1:
            # Add more meaningful sentences
            added_count = 0
            for sentence in sentences:
                if sentence not in summary and self.is_meaningful_sentence(sentence) and added_count < 2:
                    summary = sentence + ". " + summary
                    added_count += 1
        
        return summary
    
    def _calculate_sentence_score(self, sentence, position, total_sentences):
        """Calculate score for a sentence"""
        words = sentence.split()
        word_count = len(words)
        
        # Base score from word count
        score = word_count * 0.1
        
        # Position bonus (first and last sentences are important)
        if position < 2 or position > total_sentences - 3:
            score += 2
        
        # Keyword bonus - Türkçe toplantı anahtar kelimeleri
        turkish_keywords = [
            'önemli', 'karar', 'sonuç', 'önerilen', 'yapılacak', 'plan',
            'amaç', 'hedef', 'strateji', 'çözüm', 'problem', 'sorun',
            'başarı', 'başarılı', 'başarısız', 'gelişim', 'ilerleme',
            'toplantı', 'görüşme', 'müzakere', 'anlaşma', 'sözleşme',
            'proje', 'çalışma', 'iş', 'görev', 'sorumluluk', 'takım',
            'ekip', 'birlikte', 'ortak', 'paylaş', 'bilgi', 'veri',
            'rapor', 'sunum', 'analiz', 'değerlendirme', 'görüş',
            'fikir', 'öneri', 'teklif', 'düşünce', 'yorum', 'eleştiri',
            'kabul', 'onay', 'süreç', 'yasak', 'giriş', 'göster', 'işlem'
        ]
        
        sentence_lower = sentence.lower()
        keyword_count = sum(1 for keyword in turkish_keywords if keyword in sentence_lower)
        score += keyword_count * 3
        
        # Question bonus (sorular önemli)
        if '?' in sentence or any(word in sentence_lower for word in ['nasıl', 'neden', 'hangi', 'kim', 'ne zaman']):
            score += 2
        
        # Action words bonus (eylem kelimeleri)
        action_words = ['yap', 'et', 'git', 'gel', 'al', 'ver', 'bul', 'ara', 'çalış', 'araştır', 'göster']
        action_count = sum(1 for word in action_words if word in sentence_lower)
        score += action_count * 1.5
        
        # Length penalty (too long or too short sentences)
        if word_count < 3:
            score -= 1
        elif word_count > 25:
            score -= 0.5
        
        return score
    
    def summarize_text(self, text, max_length=150, min_length=50):
        """Summarize text using smart method"""
        if not text.strip():
            return ""
        
        # Use smart summarization
        summary = self.create_smart_summary(text)
        
        # If summary is empty or too short, return original
        if len(summary.strip()) < 10:
            return text.strip()
        
        # Limit length if needed
        if len(summary) > max_length:
            sentences = sent_tokenize(summary, language='turkish')
            limited_summary = ""
            for sentence in sentences:
                if len(limited_summary + sentence) <= max_length:
                    limited_summary += sentence + " "
                else:
                    break
            summary = limited_summary.strip()
        
        return summary
    
    def summarize_meeting(self, speaker_groups):
        """Summarize meeting by speaker - Türkçe optimize"""
        meeting_summary = {
            "genel_ozet": "",
            "konusmaci_ozetleri": {},
            "anahtar_noktalar": []
        }
        
        all_text = ""
        
        # Process each speaker
        for speaker, segments in speaker_groups.items():
            speaker_text = " ".join([seg["text"] for seg in segments])
            all_text += " " + speaker_text
            
            # Summarize individual speaker
            if speaker_text.strip():
                speaker_summary = self.summarize_text(speaker_text, max_length=100)
                meeting_summary["konusmaci_ozetleri"][speaker] = speaker_summary
            else:
                # Boş konuşmacı için varsayılan özet
                meeting_summary["konusmaci_ozetleri"][speaker] = "Bu konuşmacı kısa süreli konuşma yaptı."
        
        # General summary - her zaman özet oluştur
        if all_text.strip():
            general_summary = self.summarize_text(all_text, max_length=200)
            meeting_summary["genel_ozet"] = general_summary
        else:
            # Eğer metin yoksa, speaker_groups'dan bilgi al
            speaker_count = len(speaker_groups)
            total_segments = sum(len(segments) for segments in speaker_groups.values())
            meeting_summary["genel_ozet"] = f"Toplantıda {speaker_count} konuşmacı {total_segments} segment halinde konuştu."
        
        # Extract key points - her zaman anahtar noktalar çıkar
        if all_text.strip():
            sentences = sent_tokenize(all_text, language='turkish')
            key_sentences = []
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                if any(word in sentence_lower for word in [
                    'önemli', 'karar', 'sonuç', 'önerilen', 'yapılacak',
                    'plan', 'amaç', 'hedef', 'strateji', 'çözüm', 'proje',
                    'görev', 'sorumluluk', 'takım', 'ekip', 'birlikte',
                    'kabul', 'onay', 'süreç', 'yasak', 'giriş', 'göster',
                    'evet', 'hayır', 'tamam', 'doğru', 'yanlış', 'katılıyorum',
                    'işlem', 'sistem', 'proje', 'çalışma', 'toplantı', 'görüşme',
                    'plan', 'amaç', 'hedef', 'strateji', 'çözüm', 'problem', 'sorun',
                    'başarı', 'gelişim', 'ilerleme', 'müzakere', 'anlaşma', 'sözleşme',
                    'görev', 'sorumluluk', 'takım', 'ekip', 'birlikte', 'ortak',
                    'paylaş', 'bilgi', 'veri', 'rapor', 'sunum', 'analiz', 'değerlendirme',
                    'görüş', 'fikir', 'öneri', 'teklif', 'düşünce', 'yorum', 'eleştiri',
                    'kabul', 'onay', 'süreç', 'yasak', 'giriş', 'göster', 'işlem',
                    'sistem', 'proje', 'çalışma', 'toplantı', 'görüşme',
                    'plan', 'amaç', 'hedef', 'strateji', 'çözüm', 'problem', 'sorun',
                    'başarı', 'gelişim', 'ilerleme', 'müzakere', 'anlaşma', 'sözleşme',
                    'görev', 'sorumluluk', 'takım', 'ekip', 'birlikte', 'ortak',
                    'paylaş', 'bilgi', 'veri', 'rapor', 'sunum', 'analiz', 'değerlendirme',
                    'görüş', 'fikir', 'öneri', 'teklif', 'düşünce', 'yorum', 'eleştiri',
                ]):
                    key_sentences.append(sentence)
            
            meeting_summary["anahtar_noktalar"] = key_sentences[:3]
        else:
            # Eğer anahtar nokta yoksa, ilk cümleyi al
            if all_text.strip():
                sentences = sent_tokenize(all_text, language='turkish')
                if sentences:
                    meeting_summary["anahtar_noktalar"] = [sentences[0]]
        
        return meeting_summary