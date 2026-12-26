import asyncio
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import aiohttp
import cv2
import numpy as np


def _init_ffmpeg_opts():
    """RTSP-опции OpenCV — один раз на процесс."""
    existing = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    opts: dict[str, str] = {}
    if existing:
        for part in existing.split("|"):
            if ";" in part:
                k, v = part.split(";", 1)
                opts[k] = v
    opts.setdefault("rtsp_transport", "tcp")
    opts.setdefault("timeout", "5000000")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(
        f"{k};{v}" for k, v in opts.items()
    )


_init_ffmpeg_opts()

# YOLO не thread-safe при параллельном инференсе на одном инстансе
_YOLO_LOCK = threading.Lock()


class CameraHandler(threading.Thread):
    def __init__(self, camera_config: dict, telegram_config: dict, yolo_model,
                 device: str = "cpu", system_optimizer=None):
        super().__init__(daemon=True, name=f"Camera-{camera_config.get('name', 'unnamed')}")
        self.camera_config = camera_config
        self.telegram_config = telegram_config
        self.yolo_model = yolo_model
        self.device = device
        self.system_optimizer = system_optimizer

        self.name: str = camera_config["name"]
        self.rtsp_url: str = camera_config["rtsp_url"]
        self.enabled: bool = camera_config.get("enabled", True)

        self.fps: int = max(1, int(camera_config.get("fps", 25)))
        self.record_audio: bool = bool(camera_config.get("record_audio", False))

        self.detect_motion: bool = bool(camera_config.get("detect_motion", True))
        self.detect_objects: bool = bool(camera_config.get("detect_objects", False))
        self.motion_sensitivity: float = float(camera_config.get("motion_sensitivity", 0.05))
        self.min_motion_frames: int = max(1, int(camera_config.get("min_motion_frames", 3)))
        self.object_types: list[str] = list(camera_config.get("object_types", ["person"]))
        self.object_confidence: float = float(camera_config.get("object_confidence", 0.5))

        self.send_photo: bool = bool(camera_config.get("send_photo", True))
        self.send_video: bool = bool(camera_config.get("send_video", True))
        self.draw_boxes: bool = bool(camera_config.get("draw_boxes", True))
        self.telegram_chat_id = camera_config.get("telegram_chat_id")

        self.reconnect_attempts: int = max(1, int(camera_config.get("reconnect_attempts", 5)))
        self.reconnect_delay: int = max(1, int(camera_config.get("reconnect_delay", 10)))

        self.test_frame_on_start: bool = bool(camera_config.get("test_frame_on_start", False))
        self.test_video_on_start: bool = bool(camera_config.get("test_video_on_start", False))

        self.video_duration: int = max(1, int(camera_config.get("video_duration", 15)))
        self.event_cooldown: int = max(0, int(camera_config.get("event_cooldown", 30)))

        self.stop_event = threading.Event()
        self.capture: cv2.VideoCapture | None = None
        self.capture_lock = threading.Lock()
        self._capture_broken = False
        self.recording_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix=f"cam-{self.name}"
        )

        self.back_sub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self.motion_frame_count = 0
        self.last_event_time: datetime | None = None

        self.frame_count = 0
        self.error_count = 0
        self.last_frame_time: datetime | None = None

        self.camera_width = camera_config.get("width")
        self.camera_height = camera_config.get("height")

        if self.detect_objects and not self.detect_motion:
            logging.warning(f"Камера {self.name}: detect_objects требует detect_motion. "
                            f"Включаем motion.")
            self.detect_motion = True

        logging.info(f"Камера {self.name}: инициализирована, URL={self._mask_url(self.rtsp_url)}")

    @staticmethod
    def _mask_url(url: str) -> str:
        if "@" in url and "://" in url:
            proto, rest = url.split("://", 1)
            _, host = rest.split("@", 1)
            return f"{proto}://***:***@{host}"
        return url

    # ---------------- Захват ----------------

    def _open_capture_locked(self) -> bool:
        try:
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                logging.error(f"Камера {self.name}: не удалось открыть поток")
                return False
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w > 0 and h > 0:
                self.camera_width, self.camera_height = w, h
            self.capture = cap
            logging.info(f"Камера {self.name}: поток открыт "
                         f"({self.camera_width}x{self.camera_height})")
            return True
        except Exception as e:
            logging.error(f"Камера {self.name}: ошибка открытия: {e}")
            self.capture = None
            return False

    def _close_capture_locked(self):
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
            self.capture = None

    def _close_capture(self):
        with self.capture_lock:
            self._close_capture_locked()

    def _read_frame_sync(self) -> np.ndarray | None:
        with self.capture_lock:
            if self._capture_broken:
                self._close_capture_locked()
                self._capture_broken = False
            if self.capture is None:
                if not self._open_capture_locked():
                    return None
            cap = self.capture
        try:
            ret, frame = cap.read()
        except Exception as e:
            logging.error(f"Камера {self.name}: ошибка чтения кадра: {e}")
            self._capture_broken = True
            return None
        if not ret or frame is None:
            self._capture_broken = True
            return None
        return frame

    async def _read_frame(self) -> np.ndarray | None:
        loop = asyncio.get_running_loop()  # Python 3.12: только внутри async
        return await loop.run_in_executor(self.executor, self._read_frame_sync)

    # ---------------- Вспомогательное ----------------

    def _motion_zone(self, frame: np.ndarray, mask: np.ndarray) -> str:
        h, w = frame.shape[:2]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "неизвестно"
        cx_t = cy_t = area_t = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < 100:
                continue
            x, y, wc, hc = cv2.boundingRect(c)
            cx_t += (x + wc / 2) * area
            cy_t += (y + hc / 2) * area
            area_t += area
        if area_t == 0:
            return "неизвестно"
        cx, cy = cx_t / area_t, cy_t / area_t
        return f"{'слева' if cx < w / 2 else 'справа'} {'вверху' if cy < h / 2 else 'внизу'}"

    def _draw_motion(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return frame
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 100:
            return frame
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return frame

    def _filter_objects(self, results) -> list[str]:
        if not results:
            return []
        out: list[str] = []
        names = getattr(self.yolo_model, "names", {})
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id) if isinstance(names, dict) else names[cls_id]
                if cls_name in self.object_types:
                    out.append(cls_name)
        return out

    # ---------------- Telegram ----------------

    async def _telegram_send(self, method: str, file_path: str,
                             file_field: str, caption: str) -> bool:
        bot_token = self.telegram_config.get("bot_token")
        chat_id = self.telegram_chat_id or self.telegram_config.get("default_chat_id")
        if not bot_token or not chat_id:
            logging.error(f"Камера {self.name}: не настроен Telegram")
            return False

        url = f"https://api.telegram.org/bot{bot_token}/{method}"
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    with open(file_path, "rb") as f:
                        form = aiohttp.FormData()
                        form.add_field("chat_id", str(chat_id))
                        form.add_field("caption", (caption or "")[:1024])
                        form.add_field(file_field, f, filename=os.path.basename(file_path))
                        async with session.post(
                            url, data=form,
                            timeout=aiohttp.ClientTimeout(total=120),
                        ) as resp:
                            if resp.status == 200:
                                logging.info(f"Камера {self.name}: {method} отправлен")
                                return True
                            text = await resp.text()
                            logging.error(f"Камера {self.name}: {method} попытка "
                                          f"{attempt}: {resp.status} {text[:200]}")
            except asyncio.TimeoutError:
                logging.error(f"Камера {self.name}: {method} таймаут (попытка {attempt})")
            except Exception as e:
                logging.error(f"Камера {self.name}: {method} ошибка "
                              f"(попытка {attempt}): {e}")
            if attempt < max_retries:
                await asyncio.sleep(2 * attempt)
        return False

    async def _send_photo(self, frame: np.ndarray, caption: str):
        tmp: str | None = None
        try:
            fd, tmp = tempfile.mkstemp(suffix=".jpg", prefix="motion_")
            os.close(fd)
            cv2.imwrite(tmp, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            await self._telegram_send("sendPhoto", tmp, "photo", caption)
        except Exception as e:
            logging.error(f"Камера {self.name}: ошибка отправки фото: {e}")
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # ---------------- Видео ----------------

    def _ffmpeg_video_cmd(self, out_path: str, codec: str, threads: int) -> list[str]:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(threads),
            "-rtsp_transport", "tcp",
            "-timeout", "5000000",       # input option — ДО -i
            "-i", self.rtsp_url,
            "-t", str(self.video_duration),
            "-c:v", codec,
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
        ]
        if self.record_audio:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", out_path]
        return cmd

    async def _run_ffmpeg(self, cmd: list[str], timeout: float) -> tuple[bool, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return False, "timeout"
        if proc.returncode != 0:
            return False, stderr.decode()[:300]
        return True, ""

    async def _record_and_send(self, caption: str):
        if not self.recording_lock.acquire(blocking=False):
            logging.info(f"Камера {self.name}: запись уже идёт, пропуск")
            return
        try:
            fd, tmp = tempfile.mkstemp(suffix=".mp4", prefix="video_")
            os.close(fd)
            os.remove(tmp)  # пусть ffmpeg создаст заново
            try:
                codec = (self.system_optimizer.get_recommended_codec()
                         if self.system_optimizer else "libx264")
                threads = (self.system_optimizer.get_ffmpeg_threads()
                           if self.system_optimizer else 4)

                ok, err = await self._run_ffmpeg(
                    self._ffmpeg_video_cmd(tmp, codec, threads),
                    timeout=self.video_duration + 15,
                )
                if not ok:
                    logging.error(f"Камера {self.name}: запись ({codec}) не удалась: {err}")
                    if codec != "libx264":
                        logging.info(f"Камера {self.name}: fallback → libx264")
                        ok, err = await self._run_ffmpeg(
                            self._ffmpeg_video_cmd(tmp, "libx264", 4),
                            timeout=self.video_duration + 15,
                        )
                        if not ok:
                            logging.error(f"Камера {self.name}: fallback не удался: {err}")
                            return
                    else:
                        return

                if not os.path.exists(tmp) or os.path.getsize(tmp) < 1000:
                    logging.error(f"Камера {self.name}: пустой видеофайл")
                    return
                size_mb = os.path.getsize(tmp) / (1024 * 1024)
                if size_mb > 50:
                    logging.warning(f"Камера {self.name}: видео {size_mb:.1f}MB > 50MB")
                    return
                await self._telegram_send("sendVideo", tmp, "video", caption)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        except Exception as e:
            logging.error(f"Камера {self.name}: ошибка записи видео: {e}")
        finally:
            self.recording_lock.release()

    # ---------------- Жизненный цикл ----------------

    def stop(self):
        self.stop_event.set()

    def run(self):
        try:
            asyncio.run(self._run_async())
        except Exception as e:
            logging.error(f"Камера {self.name}: необработанная ошибка: {e}", exc_info=True)
        finally:
            self._close_capture()
            self.executor.shutdown(wait=False)

    async def _run_async(self):
        if not self.enabled:
            logging.info(f"Камера {self.name}: отключена")
            return

        logging.info(f"Камера {self.name}: запуск")

        if self.test_frame_on_start:
            frame = await self._read_frame()
            if frame is not None:
                await self._send_photo(frame, f"Тестовый кадр: {self.name}")
        if self.test_video_on_start:
            await self._record_and_send(f"Тестовое видео: {self.name}")

        attempt = 0
        while not self.stop_event.is_set():
            try:
                await self._process_stream()
                if self.stop_event.is_set():
                    break
                attempt += 1
                if attempt >= self.reconnect_attempts:
                    logging.error(f"Камера {self.name}: лимит переподключений")
                    break
                delay = min(self.reconnect_delay * (2 ** (attempt - 1)), 60)
                logging.info(f"Камера {self.name}: переподключение через {delay}с")
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=delay)
                    break
                except asyncio.TimeoutError:
                    pass
            except Exception as e:
                attempt += 1
                self.error_count += 1
                logging.error(f"Камера {self.name}: ошибка ({attempt}/"
                              f"{self.reconnect_attempts}): {e}")
                if attempt >= self.reconnect_attempts:
                    break
                try:
                    await asyncio.wait_for(
                        self.stop_event.wait(),
                        timeout=min(self.reconnect_delay * (2 ** (attempt - 1)), 60),
                    )
                    break
                except asyncio.TimeoutError:
                    pass

        logging.info(f"Камера {self.name}: остановка")

    async def _process_stream(self):
        self.motion_frame_count = 0

        while not self.stop_event.is_set():
            frame = await self._read_frame()
            if frame is None:
                logging.warning(f"Камера {self.name}: поток недоступен")
                return

            self.frame_count += 1
            self.last_frame_time = datetime.now()
            h, w = frame.shape[:2]
            if (w, h) != (self.camera_width, self.camera_height):
                self.camera_width, self.camera_height = w, h

            if not self.detect_motion:
                continue

            fg_mask = self.back_sub.apply(frame)
            _, fg_mask = cv2.threshold(fg_mask, 25, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

            motion_pixels = int(np.count_nonzero(fg_mask))
            motion_threshold = self.motion_sensitivity * (w * h)

            if motion_pixels > motion_threshold:
                self.motion_frame_count += 1
                if self.motion_frame_count >= self.min_motion_frames:
                    await self._handle_event(frame, fg_mask)
                    self.motion_frame_count = 0
            else:
                self.motion_frame_count = 0

    async def _handle_event(self, frame: np.ndarray, fg_mask: np.ndarray):
        now = datetime.now()
        if (self.last_event_time
                and (now - self.last_event_time).total_seconds() < self.event_cooldown):
            return
        self.last_event_time = now

        zone = self._motion_zone(frame, fg_mask) if fg_mask is not None else "неизвестно"
        logging.info(f"Камера {self.name}: событие (зона '{zone}')")

        screenshot = frame.copy()
        caption = (f"Камера: {self.name}\n"
                   f"Зона: {zone}\n"
                   f"Время: {now.strftime('%H:%M:%S')}")

        if self.detect_objects:
            try:
                with _YOLO_LOCK:
                    # device передаём на инференс — работает и без .to() в main
                    results = self.yolo_model(
                        frame,
                        conf=self.object_confidence,
                        device=self.device,
                        verbose=False,
                    )
                detected = self._filter_objects(results)
                if not detected:
                    logging.info(f"Камера {self.name}: объектов нет")
                    return
                counts: dict[str, int] = {}
                for obj in detected:
                    counts[obj] = counts.get(obj, 0) + 1
                caption += "\n" + ", ".join(f"{k}: {v}" for k, v in counts.items())
                if self.draw_boxes and results:
                    screenshot = results[0].plot()
            except Exception as e:
                logging.error(f"Камера {self.name}: ошибка YOLO: {e}")

        if self.send_photo:
            await self._send_photo(screenshot, caption)
        if self.send_video:
            await self._record_and_send(caption)
