#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import os
import threading
import time
from pathlib import Path
import json
from datetime import datetime

# Add modules to path
import sys
sys.path.append(str(Path(__file__).parent))

from modules.audio_recorder import AudioRecorder
from modules.speech_to_text import SpeechToText
from modules.speaker_diarization import SpeakerDiarization
from modules.text_summarization import TextSummarizer
from modules.text_preprocessor import TextProcessor
from config.settings import Config

app = Flask(__name__)
CORS(app)

# Global variables for session management
active_sessions = {}
session_lock = threading.Lock()

class WebMeetingSummarizer:
    def __init__(self):
        """Initialize the web meeting summarizer"""
        print("🚀 Web Toplantı Özetleyici başlatılıyor...")
        
        # Create necessary directories
        Config.create_directories()
        
        # Initialize modules (singleton pattern for web)
        self.audio_recorder = AudioRecorder()
        self.speech_to_text = SpeechToText(method="hybrid")
        self.speaker_diarization = SpeakerDiarization()
        self.text_summarizer = TextSummarizer()
        self.text_processor = TextProcessor()
        
        print("✅ Web modülleri başarıyla yüklendi!")
    
    def set_stt_method(self, method):
        """Change STT method dynamically"""
        valid_methods = ['whisper', 'google', 'hybrid', 'vosk']
        if method not in valid_methods:
            raise ValueError(f"Geçersiz metod: {method}. Geçerli metodlar: {valid_methods}")
        
        try:
            print(f"🔄 STT metodu değiştiriliyor: {self.speech_to_text.method} -> {method}")
            new_stt = SpeechToText(method=method)
            
            # Model yükleme kontrolü
            if method == "whisper" and not new_stt.model_loaded:
                raise Exception("Whisper modeli yüklenemedi!")
            elif method == "vosk" and new_stt.vosk_model is None:
                raise Exception("VOSK modeli yüklenemedi! Model dosyası bulunamadı.")
            
            self.speech_to_text = new_stt
            print(f"✅ STT metodu değiştirildi: {method}")
            return method
        except Exception as e:
            error_msg = f"Metod değiştirme hatası: {str(e)}"
            print(f"❌ {error_msg}")
            raise Exception(error_msg)
    
    def process_audio_file(self, audio_file):
        """Process an existing audio file"""
        # Step 1: Speech to text
        transcription_result = self.speech_to_text.transcribe(audio_file)
        
        if not transcription_result:
            raise Exception("Transkripsiyon başarısız!")
        
        # Step 2: Process segments
        segments = self.speech_to_text.process_segments(transcription_result)
        
        # Step 3: Speaker diarization (otomatik)
        segments_with_speakers = self.speaker_diarization.identify_speakers(audio_file, segments)
        speaker_groups = self.speaker_diarization.group_by_speaker(segments_with_speakers)
        
        # Step 4: Text summarization
        meeting_summary = self.text_summarizer.summarize_meeting(speaker_groups)
        
        # Step 5: Format and save results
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
        
        return results

# Global instance
meeting_summarizer = WebMeetingSummarizer()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/start-recording', methods=['POST'])
def start_recording():
    """Start recording session"""
    try:
        data = request.get_json()
        session_id = data.get('session_id', f"session_{int(time.time())}")
        duration = data.get('duration', 0)  # 0 = continuous
        
        with session_lock:
            if session_id in active_sessions:
                return jsonify({'error': 'Session already active'}), 400
            
            # Create session
            active_sessions[session_id] = {
                'status': 'recording',
                'start_time': time.time(),
                'duration': duration,
                'audio_file': None
            }
        
        # Start recording in background
        def record_audio():
            try:
                print(f"🎤 Kayıt başlatılıyor (session: {session_id})...")
                audio_file = meeting_summarizer.audio_recorder.record_meeting(duration)
                
                if not audio_file:
                    raise Exception("Ses dosyası kaydedilemedi!")
                
                print(f"✅ Kayıt tamamlandı: {audio_file}")
                
                with session_lock:
                    if session_id in active_sessions:
                        active_sessions[session_id]['audio_file'] = audio_file
                        active_sessions[session_id]['status'] = 'processing'
                
                # Process audio
                print(f"🔄 Ses dosyası işleniyor...")
                results = meeting_summarizer.process_audio_file(audio_file)
                
                print(f"✅ İşleme tamamlandı!")
                
                with session_lock:
                    if session_id in active_sessions:
                        active_sessions[session_id]['results'] = results
                        active_sessions[session_id]['status'] = 'completed'
                        
            except Exception as e:
                import traceback
                error_msg = str(e)
                traceback.print_exc()
                print(f"❌ Hata (session {session_id}): {error_msg}")
                with session_lock:
                    if session_id in active_sessions:
                        active_sessions[session_id]['status'] = 'error'
                        active_sessions[session_id]['error'] = error_msg
        
        thread = threading.Thread(target=record_audio)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'session_id': session_id,
            'status': 'started',
            'message': 'Recording started'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop-recording', methods=['POST'])
def stop_recording():
    """Stop recording session"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        
        if not session_id:
            return jsonify({'error': 'Session ID required'}), 400
        
        with session_lock:
            if session_id not in active_sessions:
                return jsonify({'error': 'Session not found'}), 404
            
            # Stop recording
            meeting_summarizer.audio_recorder.stop_recording()
            
            # Update session status
            active_sessions[session_id]['status'] = 'stopped'
            
        return jsonify({
            'session_id': session_id,
            'status': 'stopped',
            'message': 'Recording stopped'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/status/<session_id>')
def get_status(session_id):
    """Get session status"""
    try:
        with session_lock:
            if session_id not in active_sessions:
                return jsonify({'error': 'Session not found'}), 404
            
            session = active_sessions[session_id]
            response = {
                'session_id': session_id,
                'status': session['status'],
                'start_time': session['start_time']
            }
            
            if session['status'] == 'completed' and 'results' in session:
                response['results'] = session['results']
            elif session['status'] == 'error' and 'error' in session:
                response['error'] = session['error']
            
            return jsonify(response)
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload-audio', methods=['POST'])
def upload_audio():
    """Upload and process audio file"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"uploaded_{timestamp}_{file.filename}"
        filepath = Config.AUDIO_DIR / filename
        file.save(str(filepath))
        
        # Process audio
        results = meeting_summarizer.process_audio_file(str(filepath))
        
        return jsonify({
            'status': 'completed',
            'results': results,
            'audio_file': filename
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download processed files"""
    try:
        file_path = Config.OUTPUT_DIR / filename
        if file_path.exists():
            return send_file(str(file_path), as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/set-method', methods=['POST'])
def set_method():
    """Set STT method"""
    try:
        data = request.get_json()
        method = data.get('method')
        
        if not method:
            return jsonify({'error': 'Method parameter required'}), 400
        
        new_method = meeting_summarizer.set_stt_method(method)
        
        return jsonify({
            'status': 'success',
            'method': new_method,
            'message': f'STT metodu {new_method} olarak ayarlandı'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get-method', methods=['GET'])
def get_method():
    """Get current STT method"""
    try:
        current_method = meeting_summarizer.speech_to_text.method
        return jsonify({
            'method': current_method,
            'model_loaded': meeting_summarizer.speech_to_text.model_loaded
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': meeting_summarizer.speech_to_text.model_loaded,
        'current_method': meeting_summarizer.speech_to_text.method
    })

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = Path(__file__).parent / 'templates'
    templates_dir.mkdir(exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = Path(__file__).parent / 'static'
    static_dir.mkdir(exist_ok=True)
    
    print("🌐 Web uygulaması başlatılıyor...")
    print("📱 http://localhost:8080 adresinden erişebilirsiniz")
    
    app.run(host='0.0.0.0', port=8080, debug=True) 