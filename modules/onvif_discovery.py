import ipaddress
import logging
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor

import requests
from onvif import ONVIFCamera


class ONVIFDiscovery:
    def __init__(self):
        self.wsdl_dir = "/usr/share/onvif/wsdl/"
        self.timeout = 5

    # ---------- Discovery ----------

    def discover_cameras(self, subnet=None):
        cameras = []
        if not subnet:
            subnet = self.get_local_subnet()
            if not subnet:
                logging.error("Не удалось определить подсеть")
                return cameras

        logging.info(f"Поиск камер в {subnet}")
        try:
            network = ipaddress.ip_network(subnet, strict=False)
        except ValueError as e:
            logging.error(f"Некорректная подсеть {subnet}: {e}")
            return cameras

        ips = [str(ip) for ip in list(network.hosts())[:255]]
        with ThreadPoolExecutor(max_workers=50) as ex:
            futures = [ex.submit(self.check_onvif_camera, ip) for ip in ips]
            for fut in futures:
                try:
                    res = fut.result(timeout=10)
                    if res:
                        cameras.append(res)
                except Exception:
                    continue
        return cameras

    def get_local_subnet(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            parts = ip.split(".")
            return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24"
        except Exception as e:
            logging.error(f"Ошибка определения подсети: {e}")
            return None

    # ---------- Probe ----------

    def check_onvif_camera(self, ip):
        for port in (80, 8080, 8899, 5000, 8081):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2)
                rc = sock.connect_ex((ip, port))
                sock.close()
                if rc != 0:
                    continue
                if self._soap_probe(ip, port):
                    info = self.get_camera_info(ip, port)
                    info["ip"] = ip
                    info["port"] = port
                    return info
            except Exception:
                continue
        return None

    def _soap_probe(self, ip, port) -> bool:
        """GetSystemDateAndTime (без авторизации) — стандартный ONVIF-пробник."""
        soap = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            '  <s:Body>'
            '    <tds:GetSystemDateAndTime '
            'xmlns:tds="http://www.onvif.org/ver10/device/wsdl"/>'
            '  </s:Body>'
            '</s:Envelope>'
        )
        try:
            r = requests.post(
                f"http://{ip}:{port}/onvif/device_service",
                data=soap,
                headers={"Content-Type": "application/soap+xml; charset=utf-8"},
                timeout=3,
            )
            return r.status_code == 200 and "GetSystemDateAndTimeResponse" in r.text
        except Exception:
            return False

    def get_camera_info(self, ip, port):
        try:
            cam = ONVIFCamera(ip, port, "", "", self.wsdl_dir)
            di = cam.devicemgmt.GetDeviceInformation()
            return {
                "manufacturer": getattr(di, "Manufacturer", "Unknown"),
                "model": getattr(di, "Model", "IP Camera"),
                "firmware": getattr(di, "FirmwareVersion", "Unknown"),
                "serial": getattr(di, "SerialNumber", "Unknown"),
            }
        except Exception:
            return {"manufacturer": "Unknown", "model": "IP Camera",
                    "firmware": "Unknown", "serial": "Unknown"}

    # ---------- RTSP ----------

    def get_rtsp_url(self, ip, username, password, port=80):
        try:
            cam = ONVIFCamera(ip, port, username, password, self.wsdl_dir)
            media = cam.create_media_service()
            profiles = media.GetProfiles()
            if not profiles:
                return self.guess_rtsp_url(ip, username, password)

            profile = profiles[0]
            req = media.create_type("GetStreamUri")
            req.ProfileToken = profile.token
            req.StreamSetup = {
                "Stream": "RTP-Unicast",
                "Transport": {"Protocol": "RTSP"},
            }
            uri = media.GetStreamUri(req)
            rtsp_url = uri.Uri
            if username and password and "@" not in rtsp_url:
                parts = rtsp_url.split("://", 1)
                if len(parts) == 2:
                    rtsp_url = f"{parts[0]}://{username}:{password}@{parts[1]}"
            return rtsp_url
        except Exception as e:
            logging.error(f"Ошибка получения RTSP URL для {ip}: {e}")
            return self.guess_rtsp_url(ip, username, password)

    def guess_rtsp_url(self, ip, username, password):
        paths = [
            f"rtsp://{username}:{password}@{ip}:554/stream1",
            f"rtsp://{username}:{password}@{ip}:554/stream2",
            f"rtsp://{username}:{password}@{ip}:554/h264",
            f"rtsp://{username}:{password}@{ip}:554/live",
            f"rtsp://{username}:{password}@{ip}:554/video",
            f"rtsp://{username}:{password}@{ip}:554/onvif1",
            f"rtsp://{username}:{password}@{ip}:554/ch01.264",
            f"rtsp://{username}:{password}@{ip}:554/av0_0",
            f"rtsp://{username}:{password}@{ip}:554/11",
        ]
        for url in paths:
            try:
                r = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-rtsp_transport", "tcp",
                     "-timeout", "3000000", url],
                    capture_output=True, timeout=6
                )
                if r.returncode == 0:
                    return url
            except Exception:
                continue
        return f"rtsp://{username}:{password}@{ip}:554/stream1"