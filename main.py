import json
import logging
import os
import time
from collections import defaultdict

import yaml
from ultralytics import YOLO

from modules.camera_handler import CameraHandler
from modules.onvif_discovery import ONVIFDiscovery
from modules.system_optimizer import SystemOptimizer


def setup_logging():
    from logging.handlers import RotatingFileHandler
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    os.makedirs("logs", exist_ok=True)
    fh = RotatingFileHandler(
        "logs/camera_system.log", maxBytes=10 * 1024 * 1024, backupCount=5
    )
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


def load_config(filename: str) -> dict | None:
    try:
        with open(filename, "r", encoding="utf-8") as f:
            if filename.endswith(".json"):
                return json.load(f)
            if filename.endswith((".yaml", ".yml")):
                return yaml.safe_load(f)
            logging.error(f"Неподдерживаемый формат: {filename}")
            return None
    except FileNotFoundError:
        logging.error(f"Файл не найден: {filename}")
        return None
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        logging.error(f"Ошибка парсинга {filename}: {e}")
        return None


def validate_camera_config(cameras: list) -> bool:
    if not isinstance(cameras, list) or not cameras:
        logging.error("Список камер пуст или не список")
        return False

    required = ["name", "rtsp_url"]
    defaults = {
        "enabled": True,
        "detect_motion": True,
        "detect_objects": False,
        "send_photo": True,
        "send_video": True,
        "draw_boxes": True,
        "test_frame_on_start": False,
        "test_video_on_start": False,
        "object_types": ["person"],
        "object_confidence": 0.5,
        "motion_sensitivity": 0.05,
        "min_motion_frames": 3,
        "fps": 25,
        "record_audio": False,
        "reconnect_attempts": 5,
        "reconnect_delay": 10,
        "video_duration": 15,
        "event_cooldown": 30,
    }

    for cam in cameras:
        name = cam.get("name", "N/A")
        for k in required:
            if k not in cam or not cam[k]:
                logging.error(f"Камера {name}: отсутствует '{k}'")
                return False
        for k, v in defaults.items():
            cam.setdefault(k, v)

        try:
            cam["fps"] = int(cam["fps"])
            if not 1 <= cam["fps"] <= 60:
                raise ValueError
        except (ValueError, TypeError):
            logging.error(f"Камера {name}: fps должен быть 1-60")
            return False

        for key in ("motion_sensitivity", "object_confidence"):
            try:
                cam[key] = float(cam[key])
                if not 0.0 <= cam[key] <= 1.0:
                    raise ValueError
            except (ValueError, TypeError):
                logging.error(f"Камера {name}: {key} должен быть 0.0-1.0")
                return False

        try:
            cam["min_motion_frames"] = int(cam["min_motion_frames"])
            if cam["min_motion_frames"] < 1:
                raise ValueError
        except (ValueError, TypeError):
            logging.error(f"Камера {name}: min_motion_frames должен быть >= 1")
            return False

        if not isinstance(cam["object_types"], list):
            logging.error(f"Камера {name}: object_types должен быть списком")
            return False

    return True


def interactive_camera_setup() -> list:
    print("\n" + "=" * 60)
    print("НАСТРОЙКА КАМЕР")
    print("=" * 60)

    print("\nПоиск камер...")
    subnet = input("Подсеть [Enter — автоопределение]: ").strip() or None
    discoverer = ONVIFDiscovery()
    cameras = discoverer.discover_cameras(subnet)

    if not cameras:
        print("\nКамеры не найдены.")
        if input("Добавить вручную? (y/n): ").lower() == "y":
            return manual_camera_input()
        return []

    print(f"\nНайдено: {len(cameras)}")
    selected = []
    for i, c in enumerate(cameras, 1):
        print(f"\n--- {i}. IP {c['ip']} ({c.get('manufacturer', '?')} "
              f"{c.get('model', '?')}) ---")
        user = input(f"Логин [{c['ip']}] (admin): ").strip() or "admin"
        pwd = input(f"Пароль для {c['ip']}: ").strip()
        if not pwd:
            print("Пропуск (пустой пароль)")
            continue
        rtsp = discoverer.get_rtsp_url(c["ip"], user, pwd)
        if not rtsp:
            print("❌ Не удалось получить RTSP")
            continue
        name = input(f"Название [{c['ip']}]: ").strip() or c["ip"]
        selected.append({
            "name": name,
            "rtsp_url": rtsp,
            "ip": c["ip"],
            "username": user,
            "password": pwd,
            "enabled": True,
        })
        print("✅ Добавлена")
    return selected


def manual_camera_input() -> list:
    cameras = []
    print("\n--- Ручной ввод ---")
    while True:
        name = input("Название: ").strip()
        if not name:
            continue
        rtsp = input("RTSP URL: ").strip()
        if not rtsp:
            continue
        cameras.append({"name": name, "rtsp_url": rtsp, "enabled": True})
        print("✅ Добавлена")
        if input("Ещё? (y/n): ").lower() != "y":
            break
    return cameras


def save_cameras_config(cameras: list, filename: str = "config/cameras.yaml") -> bool:
    os.makedirs("config", exist_ok=True)
    try:
        with open(filename, "w", encoding="utf-8") as f:
            yaml.dump({"cameras": cameras}, f,
                      allow_unicode=True, default_flow_style=False)
        logging.info(f"Конфигурация сохранена: {filename}")
        return True
    except Exception as e:
        logging.error(f"Ошибка сохранения: {e}")
        return False


def _start_camera(camera: dict, telegram_config: dict, yolo_model,
                  device: str, optimizer) -> CameraHandler | None:
    try:
        h = CameraHandler(
            camera, telegram_config, yolo_model,
            device=device, system_optimizer=optimizer,
        )
        h.start()
        logging.info(f"✅ Камера '{camera['name']}' запущена")
        return h
    except Exception as e:
        logging.error(f"Ошибка запуска '{camera['name']}': {e}")
        return None


def main():
    setup_logging()

    cameras_config: dict | None = None
    if os.path.exists("config/cameras.yaml"):
        logging.info("Найдена существующая конфигурация")
        if input("Использовать существующую? (y/n): ").lower() != "y":
            cams = interactive_camera_setup()
            if cams:
                save_cameras_config(cams)
                cameras_config = {"cameras": cams}
    else:
        logging.info("Конфигурация не найдена")
        if input("Автопоиск камер? (y/n): ").lower() == "y":
            cams = interactive_camera_setup()
            if cams:
                save_cameras_config(cams)
                cameras_config = {"cameras": cams}

    if not cameras_config:
        cameras_config = load_config("config/cameras.yaml")
    telegram_config = load_config("config/telegram.yaml")

    if not cameras_config or not telegram_config:
        logging.error("Не удалось загрузить конфигурацию")
        return

    cameras_list = cameras_config.get("cameras", [])
    if not validate_camera_config(cameras_list):
        logging.error("Ошибки в конфигурации камер")
        return

    optimizer = SystemOptimizer()
    info = optimizer.get_system_info()

    logging.info("=" * 60)
    logging.info("СИСТЕМА")
    logging.info("=" * 60)
    logging.info(f"ОС: {info['os']}")
    logging.info(f"Python: {info['python']}")
    logging.info(f"CPU: {info['cpu']['brand']}")
    logging.info(f"Ядер (физ/лог): {info['physical_cores']} / {info['logical_cores']}")
    logging.info(f"RAM: {info['memory']['total_gb']} GB "
                 f"(доступно {info['memory']['available_gb']} GB)")

    gpu = optimizer.get_gpu_info()
    device = "cpu"
    if gpu["available"]:
        if gpu["type"] == "cuda":
            device = "cuda"
        elif gpu["type"] == "mps":
            device = "mps"
        logging.info(f"GPU: {gpu['name']} ({gpu['type']}, {gpu['memory']})")
    else:
        logging.info("GPU: не обнаружена")
    logging.info(f"YOLO device: {device}")
    logging.info("=" * 60)

    logging.info("Загрузка YOLO...")
    yolo_model = YOLO("yolov8n.pt")

    # Прогрев/перемещение — если не удалось, откатываемся на CPU
    if device != "cpu":
        try:
            yolo_model.to(device)
            logging.info(f"Модель перемещена на {device}")
        except Exception as e:
            logging.warning(f".to({device}) не удалось: {e} — fallback на CPU")
            device = "cpu"

    if device == "cpu":
        try:
            import torch
            n = optimizer.get_optimal_thread_count()
            torch.set_num_threads(n)
            logging.info(f"Потоков CPU: {n}")
        except Exception as e:
            logging.warning(f"Настройка потоков CPU: {e}")

    handlers: dict[str, CameraHandler] = {}
    restarts: dict[str, int] = defaultdict(int)
    MAX_RESTARTS = 3

    for cam in cameras_list:
        h = _start_camera(cam, telegram_config, yolo_model, device, optimizer)
        if h:
            handlers[cam["name"]] = h

    if not handlers:
        logging.error("Камеры не запущены")
        return

    logging.info(f"\n✅ Активных камер: {len(handlers)}")
    logging.info("Ctrl+C — остановка\n")

    try:
        while True:
            time.sleep(5)
            for name, h in list(handlers.items()):
                if h.is_alive():
                    continue
                if restarts[name] >= MAX_RESTARTS:
                    logging.error(f"Камера '{name}': лимит перезапусков")
                    del handlers[name]
                    continue
                restarts[name] += 1
                logging.warning(f"Камера '{name}': перезапуск "
                                f"({restarts[name]}/{MAX_RESTARTS})")
                cfg = next((c for c in cameras_list if c["name"] == name), None)
                if cfg:
                    nh = _start_camera(cfg, telegram_config, yolo_model,
                                       device, optimizer)
                    if nh:
                        handlers[name] = nh
    except KeyboardInterrupt:
        logging.info("\nЗавершение...")
        for h in handlers.values():
            h.stop()
        for h in handlers.values():
            h.join(timeout=15)
        logging.info("✅ Готово")


if __name__ == "__main__":
    main()import json
import yaml
import threading
import time
import logging
from modules.camera_handler import CameraHandler
from ultralytics import YOLO

def load_config(filename):
    """Загружает конфигурацию из JSON или YAML файла."""
    try:
        with open(filename, 'r') as f:
            if filename.endswith('.json'):
                return json.load(f)
            elif filename.endswith('.yaml') or filename.endswith('.yml'):
                return yaml.safe_load(f)
            else:
                print(f"Ошибка: Неподдерживаемый формат файла {filename}.")
                return None
    except FileNotFoundError:
        print(f"Ошибка: Файл конфигурации {filename} не найден.")
        return None
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        print(f"Ошибка: Некорректный формат в файле {filename}. {e}")
        return None

def validate_camera_config(camera_config):
    """Проверяет, что конфигурация камеры заполнена правильно."""
    required_keys = ["id", "name", "rtsp_url", "enabled", "detect_motion", "detect_objects", "telegram_chat_id", "send_photo", "send_video", "draw_boxes", "test_frame_on_start", "test_video_on_start"]
    optional_keys = ["object_types", "width", "height", "fps", "codec", "record_audio", "reconnect_attempts", "reconnect_delay"]

    for camera in camera_config:
        for key in required_keys:
            if key not in camera:
                print(f"Ошибка: Отсутствует ключ '{key}' в конфигурации камеры с id {camera.get('id', 'N/A')}")
                return False
        # Проверка опциональных полей
        for key in optional_keys:
            if key not in camera:
                print(f"Предупреждение: Отсутствует опциональный ключ '{key}' в конфигурации камеры с id {camera.get('id', 'N/A')}")
    return True

def main():
    """Основная функция."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    cameras_config = load_config("config/cameras.yaml")
    telegram_config = load_config("config/telegram.yaml")

    if not cameras_config or not telegram_config:
        logging.error("Завершение работы.")
        return

    # Извлекаем список камер из конфигурации
    if "cameras" in cameras_config:
        cameras_list = cameras_config["cameras"]
    else:
        logging.error("Ошибка: Конфигурация камер не найдена или имеет неправильный формат.")
        return

    if not validate_camera_config(cameras_list):
        logging.error("Обнаружены ошибки в конфигурации камер. Завершение работы.")
        return

    # Загрузка модели YOLO
    yolo_model = YOLO("yolov8n.pt")
    yolo_model.fuse()  # Ускорение инференса

    threads = []
    for camera in cameras_list:
        camera_thread = CameraHandler(camera, telegram_config, yolo_model, device="cpu")
        threads.append(camera_thread)
        camera_thread.start()

    try:
        while True:
            time.sleep(1)  # Держим основной поток активным
    except KeyboardInterrupt:
        logging.info("Завершение работы...")
        for thread in threads:
            thread.stop()  # Отправляем сигнал остановки каждому потоку
        for thread in threads:
            thread.join()  # Ждем завершения всех потоков
        logging.info("Все потоки завершены.")

if __name__ == "__main__":
    main()
