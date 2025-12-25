# Türkçe Toplantı Özetleyici / Turkish Meeting Summarizer

Bu uygulama, Türkçe toplantı seslerini otomatik olarak metne dönüştürür, konuşmacıları tespit eder ve toplantının özetini çıkarır.

This application automatically converts Turkish meeting audio to text, detects speakers, and generates meeting summaries.

## Özellikler / Features

- 🎤 Canlı ses kaydı / Live audio recording
- 🗣️ Türkçe konuşma tanıma (Whisper AI, Google API, VOSK) / Turkish speech recognition
- 👥 Otomatik konuşmacı tespiti ve ayrımı / Automatic speaker detection and diarization
- 📝 Otomatik metin özetleme / Automatic text summarization
- 📊 Toplantı istatistikleri / Meeting statistics
- 💾 JSON ve TXT formatında sonuç kaydetme / Save results in JSON and TXT formats
- 🌐 Web arayüzü / Web interface
- ⚙️ Çoklu STT metodu seçimi / Multiple STT method selection

## Desteklenen STT Metodları / Supported STT Methods

- **Hybrid** (Önerilen / Recommended): Google API + Whisper fallback
- **Google**: Google Speech Recognition API (İnternet gerekli / Internet required)
- **Whisper**: Yerel OpenAI Whisper modeli (Offline çalışır / Works offline)
- **VOSK**: Hızlı yerel model (Offline çalışır / Works offline)

## Kurulum / Installation

### Gereksinimler / Requirements

- Python 3.8+
- pip

### Adımlar / Steps

1. Gerekli paketleri yükleyin / Install required packages:
```bash
pip install -r requirements.txt
```

2. VOSK modeli için (opsiyonel / optional):
   - VOSK Türkçe modelini indirin: [vosk-model-small-tr-0.3](https://alphacephei.com/vosk/models)
   - Modeli proje dizinine çıkarın

3. Web uygulamasını başlatın / Start web application:
```bash
python web_app.py
```

4. Tarayıcıda açın / Open in browser:
```
http://localhost:8080
```

## Kullanım / Usage

### Web Arayüzü / Web Interface

1. Web uygulamasını başlatın
2. Tarayıcıda `http://localhost:8080` adresine gidin
3. İstediğiniz STT metodunu seçin
4. Canlı kayıt yapın veya ses dosyası yükleyin
5. Sonuçları görüntüleyin

### Komut Satırı / Command Line

```bash
# Canlı kayıt yap / Record live
python main.py --record

# Belirli süre kayıt yap / Record for specific duration
python main.py --record --duration 300

# Mevcut dosyayı işle / Process existing file
python main.py --file meeting.wav

# STT metodu seç / Select STT method
python main.py --file meeting.wav --method whisper
python main.py --file meeting.wav --method hybrid
python main.py --file meeting.wav --method vosk
```

## Proje Yapısı / Project Structure

```
speechToText/
├── config/              # Yapılandırma dosyaları / Configuration files
├── modules/            # Ana modüller / Main modules
│   ├── audio_recorder.py
│   ├── speech_to_text.py
│   ├── speaker_diarization.py
│   ├── text_summarization.py
│   └── text_preprocessor.py
├── templates/          # Web arayüzü şablonları / Web interface templates
├── audio_files/       # Kaydedilen ses dosyaları / Recorded audio files
├── outputs/           # İşlenmiş sonuçlar / Processed results
├── cache/             # Model cache / Model cache
├── main.py            # CLI uygulaması / CLI application
├── web_app.py         # Web uygulaması / Web application
└── requirements.txt   # Python bağımlılıkları / Python dependencies
```

## API Endpoints

### Web API

- `GET /api/health` - Health check
- `GET /api/get-method` - Get current STT method
- `POST /api/set-method` - Set STT method
- `POST /api/start-recording` - Start recording
- `POST /api/stop-recording` - Stop recording
- `GET /api/status/<session_id>` - Get session status
- `POST /api/upload-audio` - Upload and process audio file

## Gizlilik / Privacy

- **Hybrid/Google**: Ses dosyaları Google API'ye gönderilir / Audio files are sent to Google API
- **Whisper/VOSK**: Tamamen yerel işleme, veri dışarı gönderilmez / Fully local processing, no data sent externally

## Lisans / License

Bu proje açık kaynaklıdır / This project is open source.

## Katkıda Bulunma / Contributing

Katkılarınızı bekliyoruz! / Contributions are welcome!

## Sorun Bildirimi / Issues

Sorun bildirmek için GitHub Issues kullanın / Use GitHub Issues to report problems.
