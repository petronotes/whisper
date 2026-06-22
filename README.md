# VoiceText — Whisper на Railway

**Whisper large-v3-russian** | FastAPI | Docker | Railway

## Деплой на Railway — пошагово

### 1. Загрузи код на GitHub

```bash
git init
git add .
git commit -m "init: voicetext whisper fastapi"
git remote add origin https://github.com/ВАШ_НИК/voicetext.git
git push -u origin main
```

### 2. Создай проект на Railway

1. Зайди на [railway.app](https://railway.app) → **New Project**
2. Выбери **Deploy from GitHub repo**
3. Выбери свой репозиторий `voicetext`
4. Railway автоматически найдёт `Dockerfile` и начнёт сборку

### 3. Добавь Persistent Volume (обязательно!)

Без него модель (~3GB) будет скачиваться при каждом рестарте:

1. В проекте Railway → твой сервис → вкладка **Volumes**
2. **Add Volume** → путь монтирования: `/data` → размер `10GB`
3. Передеплой сервис

### 4. Переменные окружения (опционально)

Railway → Settings → Variables:

| Переменная | По умолчанию | Описание |
|---|---|---|
| `WHISPER_MODEL` | `antony66/whisper-large-v3-russian` | ID модели на HuggingFace |
| `WHISPER_LANG` | `russian` | Язык по умолчанию |
| `WHISPER_BATCH_SIZE` | `4` | Уменьши до 2 если OOM |
| `MAX_UPLOAD_MB` | `300` | Лимит размера файла |

`PORT` Railway задаёт автоматически — не трогай.

### 5. Открой публичный URL

Railway → Settings → Networking → **Generate Domain**

---

## API

```bash
# Транскрибация
curl -F "file=@meeting.mp3" -F "language=russian" \
  https://YOUR-APP.railway.app/transcribe

# Статус
curl https://YOUR-APP.railway.app/health
```

## Смена модели через env

- `antony66/whisper-large-v3-russian` — лучший WER для RU (6.39%)
- `openai/whisper-large-v3` — ванильный multilingual
- `bond005/whisper-large-v3-ru-podlodka` — разговорная речь

## Структура репозитория

```
voicetext/
├── main.py           <- FastAPI приложение
├── requirements.txt  <- Python зависимости (без torch)
├── Dockerfile        <- Docker образ для Railway
├── railway.toml      <- Конфиг Railway
├── .gitignore
└── README.md
```
