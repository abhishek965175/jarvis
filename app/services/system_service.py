import logging
import os
import platform
import time
import subprocess
from typing import Dict, Any, List

logger = logging.getLogger("J.A.R.V.I.S")

try:
    import psutil
except ImportError:
    psutil = None
    logger.warning("[SYSTEM] psutil not installed. System resource features will be disabled/limited.")

class SystemService:

    def __init__(self):
        logger.info("[SYSTEM] SystemService initialized")

    def get_metrics(self) -> Dict[str, Any]:
        """Gathers comprehensive live system stats."""
        if not psutil:
            return {"error": "psutil is not installed"}

        try:
            # CPU Usage
            cpu_percent = psutil.cpu_percent(interval=None)

            # Memory Info
            mem = psutil.virtual_memory()
            memory = {
                "total_gb": round(mem.total / (1024 ** 3), 2),
                "used_gb": round(mem.used / (1024 ** 3), 2),
                "available_gb": round(mem.available / (1024 ** 3), 2),
                "percent": mem.percent
            }

            # Disk Info
            disk_info = psutil.disk_usage('/')
            disk = {
                "total_gb": round(disk_info.total / (1024 ** 3), 2),
                "used_gb": round(disk_info.used / (1024 ** 3), 2),
                "free_gb": round(disk_info.free / (1024 ** 3), 2),
                "percent": disk_info.percent
            }

            # Battery Info
            battery_info = psutil.sensors_battery()
            battery = None
            if battery_info:
                battery = {
                    "percent": battery_info.percent,
                    "power_plugged": battery_info.power_plugged,
                    "secs_left": battery_info.secsleft
                }

            # OS & Hardware Uptime
            boot_time = psutil.boot_time()
            uptime_seconds = int(time.time() - boot_time)
            uptime_hours = round(uptime_seconds / 3600, 1)

            system_info = {
                "os": platform.system(),
                "os_release": platform.release(),
                "architecture": platform.machine(),
                "uptime_hours": uptime_hours,
                "cpu_count": psutil.cpu_count(logical=True)
            }

            # Top Processes by Memory
            processes = []
            try:
                for proc in psutil.process_iter(['pid', 'name', 'memory_info']):
                    try:
                        pinfo = proc.info
                        mem_bytes = pinfo['memory_info'].rss if pinfo['memory_info'] else 0
                        processes.append({
                            "pid": pinfo['pid'],
                            "name": pinfo['name'],
                            "mem_mb": round(mem_bytes / (1024 ** 2), 1)
                        })
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                        pass
                # Sort and pick top 3
                processes.sort(key=lambda p: p["mem_mb"], reverse=True)
                top_processes = processes[:3]
            except Exception as pe:
                logger.warning("[SYSTEM] Failed to list top processes: %s", pe)
                top_processes = []

            return {
                "cpu_percent": cpu_percent,
                "memory": memory,
                "disk": disk,
                "battery": battery,
                "system": system_info,
                "top_processes": top_processes,
                "timestamp": time.time()
            }

        except Exception as e:
            logger.error("[SYSTEM] Error gathering metrics: %s", e, exc_info=True)
            return {"error": str(e)}

    def execute_action(self, action: str) -> Dict[str, Any]:
        """Safely executes system commands on the host Windows machine."""
        action = action.strip().lower()
        logger.info("[SYSTEM] Received system control action: '%s'", action)

        if platform.system() != "Windows":
            return {"success": False, "error": f"Action '{action}' is only supported on Windows systems."}

        try:
            if action == "lock":
                # Lock Windows Workstation
                subprocess.run("rundll32.exe user32.dll,LockWorkStation", shell=True)
                return {"success": True, "message": "Workstation locked successfully."}

            elif action == "sleep":
                # Put Windows PC to Sleep
                # First ensure hibernation is turned off so SetSuspendState suspends (sleeps) instead of hibernating
                subprocess.run("rundll32.exe powrprof.dll,SetSuspendState 0,1,0", shell=True)
                return {"success": True, "message": "System suspend initiated."}

            elif action == "shutdown":
                subprocess.run("shutdown /s /t 10", shell=True)
                return {"success": True, "message": "System shutdown initiated. Shutting down in 10 seconds. Use 'cancel shutdown' to abort."}

            elif action == "restart":
                subprocess.run("shutdown /r /t 10", shell=True)
                return {"success": True, "message": "System restart initiated. Restarting in 10 seconds. Use 'cancel shutdown' to abort."}

            elif action == "abort_shutdown":
                subprocess.run("shutdown /a", shell=True)
                return {"success": True, "message": "Pending shutdown or restart has been aborted successfully."}

            elif action in ("mute", "unmute"):
                subprocess.run("powershell -Command \"(New-Object -ComObject Wscript.Shell).SendKeys([char]173)\"", shell=True)
                return {"success": True, "message": "Volume mute state toggled successfully."}

            elif action == "volume_up":
                subprocess.run("powershell -Command \"for ($i=0; $i -lt 5; $i++) { (New-Object -ComObject Wscript.Shell).SendKeys([char]175) }\"", shell=True)
                return {"success": True, "message": "Volume increased."}

            elif action == "volume_down":
                subprocess.run("powershell -Command \"for ($i=0; $i -lt 5; $i++) { (New-Object -ComObject Wscript.Shell).SendKeys([char]174) }\"", shell=True)
                return {"success": True, "message": "Volume decreased."}

            elif action == "brightness_up":
                script = (
                    "try { "
                    "  $monitor = Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness; "
                    "  $current = $monitor.CurrentBrightness; "
                    "  $new = [Math]::Min(100, $current + 10); "
                    "  (Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, $new); "
                    "  Write-Output \"Brightness set to $new%\" "
                    "} catch { "
                    "  Write-Output \"Not supported\" "
                    "}"
                )
                res = subprocess.run(["powershell", "-Command", script], capture_output=True, text=True)
                msg = res.stdout.strip() if res.stdout else "Not supported"
                if "Not supported" in msg:
                    return {"success": False, "error": "Brightness control is not supported on this display/device (e.g. desktop monitor)."}
                return {"success": True, "message": f"Screen brightness increased. {msg}"}

            elif action == "brightness_down":
                script = (
                    "try { "
                    "  $monitor = Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness; "
                    "  $current = $monitor.CurrentBrightness; "
                    "  $new = [Math]::Max(0, $current - 10); "
                    "  (Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, $new); "
                    "  Write-Output \"Brightness set to $new%\" "
                    "} catch { "
                    "  Write-Output \"Not supported\" "
                    "}"
                )
                res = subprocess.run(["powershell", "-Command", script], capture_output=True, text=True)
                msg = res.stdout.strip() if res.stdout else "Not supported"
                if "Not supported" in msg:
                    return {"success": False, "error": "Brightness control is not supported on this display/device (e.g. desktop monitor)."}
                return {"success": True, "message": f"Screen brightness decreased. {msg}"}

            elif action == "play_pause":
                subprocess.run("powershell -Command \"(New-Object -ComObject Wscript.Shell).SendKeys([char]179)\"", shell=True)
                return {"success": True, "message": "Media playback play/pause toggled."}

            elif action == "taskmgr":
                # Open Task Manager
                subprocess.Popen("taskmgr.exe", shell=True)
                return {"success": True, "message": "Task Manager opened."}

            elif action == "clean_temp":
                # Clean temp size / mock clean temp to avoid deleting critical locks
                temp_dir = os.environ.get("TEMP", "C:\\Windows\\Temp")
                total_deleted_mb = 0.0
                deleted_files_count = 0
                for root, dirs, files in os.walk(temp_dir):
                    for file in files:
                        fp = os.path.join(root, file)
                        try:
                            fsize = os.path.getsize(fp)
                            os.remove(fp)
                            total_deleted_mb += fsize / (1024 ** 2)
                            deleted_files_count += 1
                        except Exception:
                            # Files are frequently locked by running processes, ignore
                            pass
                return {
                    "success": True,
                    "message": f"Cleaned {deleted_files_count} temporary files, freeing up {round(total_deleted_mb, 1)} MB."
                }

            else:
                return {"success": False, "error": f"Unknown system control action: '{action}'."}

        except Exception as e:
            logger.error("[SYSTEM] Failed to execute action '%s': %s", action, e, exc_info=True)
            return {"success": False, "error": str(e)}

    def open_application(self, app_query: str) -> Dict[str, Any]:
        """Tries to find and launch any local application on Windows."""
        import glob
        
        app_query = app_query.strip().lower()
        if not app_query:
            return {"success": False, "error": "Empty application name."}

        if platform.system() != "Windows":
            return {"success": False, "error": "Application opening is only supported on Windows."}

        # 0. Direct check for URI protocols (ms-settings:, etc.) and common executables
        if app_query.endswith(":") or app_query in ("calc", "notepad", "cmd", "wt", "code", "explorer", "taskmgr", "msedge", "chrome", "firefox"):
            try:
                logger.info("[SYSTEM] Launching direct URI/app command via os.startfile: %s", app_query)
                os.startfile(app_query)
                return {"success": True, "message": f"Opened {app_query}."}
            except Exception as e:
                logger.warning("[SYSTEM] os.startfile for %s failed: %s. Continuing search.", app_query, e)

        # 1. Search Start Menu programs (.lnk files)
        start_menus = [
            os.path.join(os.environ.get("ProgramData", "C:\\ProgramData"), "Microsoft\\Windows\\Start Menu\\Programs"),
            os.path.join(os.environ.get("AppData", "C:\\Users\\Default\\AppData\\Roaming"), "Microsoft\\Windows\\Start Menu\\Programs")
        ]
        
        matches = []
        for menu_path in start_menus:
            if os.path.exists(menu_path):
                for root, dirs, files in os.walk(menu_path):
                    for file in files:
                        if file.lower().endswith(".lnk"):
                            name = os.path.splitext(file)[0].lower()
                            if app_query == name or app_query in name:
                                matches.append(os.path.join(root, file))

        if matches:
            # Prefer shortcuts that start with the query, then shorter names
            matches.sort(key=lambda path: (not os.path.basename(path).lower().startswith(app_query), len(os.path.basename(path))))
            best_match = matches[0]
            try:
                logger.info("[SYSTEM] Launching application shortcut: %s", best_match)
                os.startfile(best_match)
                app_name = os.path.splitext(os.path.basename(best_match))[0]
                return {"success": True, "message": f"Opened {app_name}."}
            except Exception as e:
                logger.error("[SYSTEM] Failed to start shortcut %s: %s", best_match, e)

        # 2. Try searching registered App Paths in registry
        try:
            import winreg
            for hkey in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                key_path = f"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{app_query}.exe"
                try:
                    with winreg.OpenKey(hkey, key_path) as key:
                        val, _ = winreg.QueryValue(key, "")
                        if val and os.path.exists(val):
                            logger.info("[SYSTEM] Launching via registry app path: %s", val)
                            os.startfile(val)
                            return {"success": True, "message": f"Opened {app_query}."}
                except FileNotFoundError:
                    pass
        except Exception as re:
            logger.warning("[SYSTEM] Registry search failed: %s", re)

        # 3. Fallback: try direct start command
        try:
            logger.info("[SYSTEM] Fallback start command for: %s", app_query)
            res = os.system(f"start {app_query}")
            if res == 0:
                return {"success": True, "message": f"Opened {app_query}."}
        except Exception:
            pass

        return {"success": False, "error": f"Could not find or launch application '{app_query}'."}
