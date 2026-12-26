import os
import platform
import multiprocessing
import logging
import subprocess
import re
import torch
import psutil
import cpuinfo

class SystemOptimizer:
    """Класс для оптимизации системы и определения доступных ресурсов"""
    
    def __init__(self):
        self.system = platform.system()
        self.cpu_info = self.get_cpu_info()
        self.memory_info = self.get_memory_info()
        self.gpu_info = self.get_gpu_info()
        
    def get_cpu_info(self):
        """Получение детальной информации о CPU"""
        try:
            cpu_info = cpuinfo.get_cpu_info()
            return {
                'brand': cpu_info.get('brand_raw', 'Unknown'),
                'arch': cpu_info.get('arch', 'Unknown'),
                'bits': cpu_info.get('bits', 64),
                'count': cpu_info.get('count', multiprocessing.cpu_count()),
                'hz': cpu_info.get('hz_actual_friendly', 'Unknown'),
                'l2_cache': cpu_info.get('l2_cache_size', 'Unknown'),
                'l3_cache': cpu_info.get('l3_cache_size', 'Unknown')
            }
        except:
            return {
                'brand': 'Unknown',
                'arch': platform.machine(),
                'bits': 64,
                'count': multiprocessing.cpu_count(),
                'hz': 'Unknown',
                'l2_cache': 'Unknown',
                'l3_cache': 'Unknown'
            }
    
    def get_memory_info(self):
        """Получение информации о памяти"""
        try:
            mem = psutil.virtual_memory()
            return {
                'total': mem.total,
                'available': mem.available,
                'percent': mem.percent,
                'total_gb': round(mem.total / (1024**3), 2),
                'available_gb': round(mem.available / (1024**3), 2)
            }
        except:
            return {
                'total': 0,
                'available': 0,
                'percent': 0,
                'total_gb': 0,
                'available_gb': 0
            }
    
    def get_gpu_info(self):
        """Определение наличия и типа GPU"""
        gpu_info = {
            'available': False,
            'type': None,
            'name': None,
            'memory': None
        }
        
        # Проверка NVIDIA CUDA
        if torch.cuda.is_available():
            try:
                gpu_info['available'] = True
                gpu_info['type'] = 'cuda'
                gpu_info['name'] = torch.cuda.get_device_name(0)
                gpu_info['memory'] = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
                
                # Получаем дополнительную информацию через nvidia-smi
                try:
                    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,compute_cap', '--format=csv,noheader'], 
                                          capture_output=True, text=True)
                    if result.returncode == 0:
                        info = result.stdout.strip().split(',')
                        if len(info) >= 1:
                            gpu_info['memory'] = info[0].strip()
                except:
                    pass
            except Exception as e:
                logging.error(f"Ошибка получения информации о CUDA GPU: {e}")
        
        # Проверка Apple Silicon MPS
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            gpu_info['available'] = True
            gpu_info['type'] = 'mps'
            gpu_info['name'] = 'Apple Silicon'
            gpu_info['memory'] = 'Shared with CPU'
        
        # Проверка OpenCL (для других GPU)
        else:
            try:
                import pyopencl as cl
                platforms = cl.get_platforms()
                if platforms:
                    for platform in platforms:
                        devices = platform.get_devices()
                        for device in devices:
                            if device.type == cl.device_type.GPU:
                                gpu_info['available'] = True
                                gpu_info['type'] = 'opencl'
                                gpu_info['name'] = device.name.strip()
                                gpu_info['memory'] = f"{device.global_mem_size / 1024**3:.1f} GB"
                                break
            except:
                pass
        
        return gpu_info
    
    def get_system_info(self):
        """Получение полной информации о системе"""
        return {
            'os': f"{self.system} {platform.release()}",
            'hostname': platform.node(),
            'python': platform.python_version(),
            'cpu': self.cpu_info,
            'memory': self.memory_info,
            'gpu': self.gpu_info,
            'physical_cores': psutil.cpu_count(logical=False),
            'logical_cores': psutil.cpu_count(logical=True)
        }
    
    def get_optimal_thread_count(self):
        """Определение оптимального количества потоков для обработки"""
        cpu_count = multiprocessing.cpu_count()
        memory_gb = self.memory_info['total_gb']
        
        # Базовая формула: используем 75% от всех ядер для CPU-bound задач
        optimal = max(1, int(cpu_count * 0.75))
        
        # Корректировка по памяти (примерно 2GB на поток для видеообработки)
        memory_limit = max(1, int(memory_gb / 2))
        optimal = min(optimal, memory_limit)
        
        # Не меньше 1 и не больше количества ядер
        optimal = max(1, min(optimal, cpu_count))
        
        return optimal
    
    def get_ffmpeg_threads(self):
        """Определение оптимального количества потоков для FFmpeg"""
        cpu_count = multiprocessing.cpu_count()
        
        # FFmpeg хорошо масштабируется, используем 75% ядер для кодирования
        ffmpeg_threads = max(1, int(cpu_count * 0.75))
        
        return ffmpeg_threads
    
    def optimize_yolo_settings(self):
        """Оптимизация настроек YOLO в зависимости от железа"""
        settings = {
            'batch_size': 1,
            'workers': 0,
            'device': 'cpu'
        }
        
        if self.gpu_info['available']:
            if self.gpu_info['type'] == 'cuda':
                settings['device'] = 'cuda'
                settings['batch_size'] = min(8, max(1, int(self.memory_info['total_gb'] / 4)))
            elif self.gpu_info['type'] == 'mps':
                settings['device'] = 'mps'
                settings['batch_size'] = 4
        else:
            # На CPU используем все доступные потоки
            settings['workers'] = self.get_optimal_thread_count()
        
        return settings
    
    def get_video_processing_params(self, width, height, fps):
        """Оптимизация параметров обработки видео"""
        params = {}
        
        # Определяем оптимальный размер для обработки
        pixel_count = width * height
        total_pixels = pixel_count * fps
        
        # Корректируем параметры в зависимости от производительности
        if self.gpu_info['available']:
            # С GPU можно обрабатывать большие разрешения
            params['resize_factor'] = 1.0
            params['process_every_n_frames'] = 1
        else:
            # На CPU可能需要 уменьшать разрешение или пропускать кадры
            if total_pixels > 1920 * 1080 * 30:  # > 1080p@30fps
                params['resize_factor'] = 0.5
                params['process_every_n_frames'] = 2
            elif total_pixels > 1280 * 720 * 25:  # > 720p@25fps
                params['resize_factor'] = 0.75
                params['process_every_n_frames'] = 1
            else:
                params['resize_factor'] = 1.0
                params['process_every_n_frames'] = 1
        
        return params
    
    def get_optimal_buffer_size(self, fps):
        """Определение оптимального размера буфера кадров"""
        # Буфер на 10 секунд видео
        base_buffer = int(fps * 10)
        
        # Корректируем в зависимости от памяти
        max_buffer_by_memory = int(self.memory_info['available_gb'] * 10)  # Приблизительно 100MB на кадр в буфере
        
        return min(base_buffer, max_buffer_by_memory)
    
    def get_recommended_codec(self):
        """Определение оптимального кодека для записи"""
        if self.gpu_info['available']:
            if self.gpu_info['type'] == 'cuda':
                return 'h264_nvenc'  # NVIDIA GPU кодирование
            else:
                return 'h264_vaapi'  # VAAPI для других GPU
        else:
            return 'libx264'  # CPU кодирование
    
    def print_system_summary(self):
        """Вывод сводки о системе"""
        logging.info("=" * 60)
        logging.info("СИСТЕМНАЯ ИНФОРМАЦИЯ")
        logging.info("=" * 60)
        logging.info(f"ОС: {self.system} {platform.release()}")
        logging.info(f"Процессор: {self.cpu_info['brand']}")
        logging.info(f"Ядер (физических/логических): {psutil.cpu_count(logical=False)}/{psutil.cpu_count(logical=True)}")
        logging.info(f"Оперативная память: {self.memory_info['total_gb']} GB")
        logging.info(f"Доступно памяти: {self.memory_info['available_gb']} GB")
        
        if self.gpu_info['available']:
            logging.info(f"GPU: {self.gpu_info['name']} ({self.gpu_info['type']})")
            logging.info(f"GPU память: {self.gpu_info['memory']}")
        else:
            logging.info("GPU: Не обнаружена")
        
        logging.info(f"Оптимальное количество потоков: {self.get_optimal_thread_count()}")
        logging.info("=" * 60)