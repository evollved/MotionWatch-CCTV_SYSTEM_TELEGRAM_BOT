```markdown
# MotionWatch — CCTV Surveillance System with Telegram Bot

Автоматизированная система видеонаблюдения с детекцией движения и объектов (YOLOv8),
поддержкой ONVIF, оптимизацией под железо и уведомлениями в Telegram.

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Возможности

- 🔍 **ONVIF discovery** — автоматический поиск камер в локальной сети
- 🎯 **Детекция движения** — фоновое вычитание MOG2 с настраиваемой чувствительностью
- 🤖 **Детекция объектов** — YOLOv8 (person, car, cat, dog и др.), фильтрация по типам
- ⚡ **GPU-ускорение** — CUDA / MPS / CPU с автоматическим выбором
- 📸 **Telegram-уведомления** — фото и видео с повторами при сбоях
- 🔄 **Автопереподключение** — экспоненциальный backoff, перезапуск упавших потоков
- 🛡️ **Cooldown** — защита от спама уведомлениями
- 📊 **Мониторинг ресурсов** — CPU, RAM, GPU при старте
- 🧪 **Тестовые кадры/видео** — проверка камеры при запуске
- 📝 **Ротация логов** — 10 MB × 5 файлов

---

## Требования

| Компонент | Минимум | Рекомендуется |
|---|---|---|
| Python | 3.12 | 3.12 |
| RAM | 4 GB | 8 GB |
| CPU | 2 ядра | 4+ ядра |
| GPU | — | NVIDIA CUDA 12.1 / Apple Silicon |
| FFmpeg | 4.4+ | 6.0+ |

> ⚠️ **Только Python 3.12.** На 3.8–3.11 не запустится из-за версий зависимостей
> (`torch 2.5`, `numpy 1.26`, `opencv 4.10`). На 3.13+ не гарантируется.

---

## Установка

### 1. Клонирование

```bash
git clone https://github.com/evollved/MotionWatch-CCTV_SYSTEM_TELEGRAM_BOT.git
cd MotionWatch-CCTV_SYSTEM_TELEGRAM_BOT
```

### 2. Виртуальное окружение

```bash
python3.12 -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
python -m pip install --upgrade pip setuptools wheel
```

### 3. Зависимости

```bash
pip install -r requirements.txt
```

**Для NVIDIA GPU** (опционально, заменить CPU-torch на CUDA-версию):

```bash
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

### 4. FFmpeg

| ОС | Команда |
|---|---|
| Debian/Ubuntu | `sudo apt install ffmpeg` |
| Fedora/RHEL | `sudo dnf install ffmpeg` |
| macOS | `brew install ffmpeg` |
| Windows | [ffmpeg.org](https://ffmpeg.org/download.html) → добавить в `PATH` |

### 5. Telegram-бот

1. Создайте бота через [@BotFather](https://t.me/BotFather), получите `bot_token`.
2. Узнайте свой `chat_id` через [@userinfobot](https://t.me/userinfobot).
3. Создайте `config/telegram.yaml`:

```yaml
bot_token: "1234567890:AAH...ваш_токен"
default_chat_id: "123456789"
```

---

## Запуск

```bash
python main.py
```

При первом запуске программа предложит:

1. **Автопоиск камер** через ONVIF (SOAP-пробинг + определение RTSP URI).
2. **Ручной ввод** — если камера не найдена.
3. **Использование существующего** `config/cameras.yaml`.

---

## Конфигурация

### Минимум

```yaml
# config/cameras.yaml
cameras:
  - name: "Входная дверь"
    rtsp_url: "rtsp://user:pass@192.168.1.100:554/stream1"
    enabled: true
```

### Полный пример со всеми параметрами

```yaml
cameras:
  - name: "Входная дверь"
    rtsp_url: "rtsp://admin:password@192.168.1.100:554/stream1"
    enabled: true

    # --- Детекция ---
    detect_motion: true              # детекция движения (MOG2)
    detect_objects: true             # детекция объектов (YOLOv8)
    motion_sensitivity: 0.05         # 0.0–1.0; доля пикселей кадра
    min_motion_frames: 3             # кадров подряд для подтверждения
    object_types: ["person", "car"]  # классы COCO для отслеживания
    object_confidence: 0.5           # 0.0–1.0

    # --- Уведомления ---
    send_photo: true                 # фото при событии
    send_video: true                 # видео при событии
    draw_boxes: true                 # рисовать bounding-boxes YOLO
    telegram_chat_id: "123456789"    # переопределить default_chat_id

    # --- Видео ---
    fps: 25                          # частота кадров
    record_audio: false              # аудио в записи (многие RTSP его не отдают)
    video_duration: 15               # длительность видео, сек

    # --- События ---
    event_cooldown: 30               # сек между уведомлениями

    # --- Подключение ---
    reconnect_attempts: 5
    reconnect_delay: 10              # базовая задержка, сек (× 2ⁿ)

    # --- Тесты при старте ---
    test_frame_on_start: false
    test_video_on_start: false
```

### Параметры по умолчанию

| Параметр | Значение | Описание |
|---|---|---|
| `enabled` | `true` | Включена ли камера |
| `detect_motion` | `true` | Детекция движения |
| `detect_objects` | `false` | Требует `detect_motion=true` |
| `motion_sensitivity` | `0.05` | 5% пикселей кадра |
| `min_motion_frames` | `3` | — |
| `object_types` | `["person"]` | — |
| `object_confidence` | `0.5` | — |
| `send_photo` | `true` | — |
| `send_video` | `true` | — |
| `draw_boxes` | `true` | — |
| `fps` | `25` | — |
| `record_audio` | `false` | — |
| `video_duration` | `15` | сек |
| `event_cooldown` | `30` | сек |
| `reconnect_attempts` | `5` | — |
| `reconnect_delay` | `10` | сек |

### Валидация

При старте `validate_camera_config()` проверяет:

- наличие обязательных полей (`name`, `rtsp_url`);
- `fps ∈ [1, 60]`;
- `motion_sensitivity`, `object_confidence ∈ [0.0, 1.0]`;
- `min_motion_frames ≥ 1`;
- `object_types` — список.

Ошибки выводятся в лог, запуск прерывается.

---

## Архитектура

```
main.py                    # точка входа, перезапуск упавших потоков
├── modules/
│   ├── camera_handler.py  # поток на камеру: захват → детекция → Telegram
│   ├── onvif_discovery.py # SOAP-пробинг, поиск RTSP URI
│   └── system_optimizer.py# CPU/GPU/RAM detection, рекомендации
├── config/
│   ├── cameras.yaml       # камеры (создаётся интерактивно)
│   └── telegram.yaml      # bot_token, default_chat_id
└── logs/
    └── camera_system.log  # ротация 10 MB × 5
```

**Поток данных на камеру:**

```
RTSP ──▶ cv2.VideoCapture (persistent)
           │
           ▼
     MOG2 (motion)
           │
      motion_detected ──▶ cooldown check
           │
           ▼
     YOLOv8 (object) ──▶ filter by object_types
           │
           ▼
     Telegram (photo / video, retry ×3)
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'distutils'`

Используется старый `requirements.txt` или Python ≠ 3.12. Обновите:

```bash
rm -rf venv
python3.12 -m venv venv && source venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### `ModuleNotFoundError: No module named 'yaml'`

Установка `pyyaml` не завершилась — обычно следствие падения на `numpy`. Смотрите предыдущую строку.

### `ONVIFError: No such file: ...wsdl/devicemgmt.wsdl`

`onvif-zeep` установлен в venv, а WSDL ищется в `/usr/share/onvif/wsdl/`. Скопируйте:

```bash
python -c "import onvif, os, shutil; \
  src = os.path.dirname(onvif.__file__) + '/wsdl'; \
  shutil.copytree(src, '/usr/share/onvif/wsdl', dirs_exist_ok=True)"
```

Либо вручную поправьте `self.wsdl_dir` в `onvif_discovery.py`.

### Камера найдена, но `capture` возвращает `None`

- Проверьте, что RTSP доступен из консоли: `ffprobe -rtsp_transport tcp <url>`.
- Убедитесь, что пароль в `rtsp_url` URL-encoded (`@` → `%40`, `#` → `%23`).
- Логи смотрите в `logs/camera_system.log`.

### YOLO работает на CPU при наличии GPU

Убедитесь, что установлена CUDA-версия torch:

```bash
python -c "import torch; print(torch.cuda.is_available())"
# True
```

Если `False` — переустановите torch с `--index-url .../cu121`.

### Видео не отправляется в Telegram

- Размер > 50 MB (лимит Bot API) — уменьшите `video_duration` или `fps`.
- `record_audio: true`, но в потоке нет аудио → FFmpeg падает. Код сделает fallback на `libx264`, но лучше поставить `record_audio: false`.
- Проверьте, что `chat_id` — корректный, и бот добавлен в чат (для групп).

---

## Лицензия

MIT © 2025 evollved
