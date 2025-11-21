import platform
import psutil
import subprocess
import socket

def get_os_info() -> dict:
    """Returns information about the operating system."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

def get_disk_usage() -> list[dict]:
    """Returns disk usage information for all mounted partitions."""
    partitions = psutil.disk_partitions()
    usage_stats = []
    for partition in partitions:
        try:
            usage = psutil.disk_usage(partition.mountpoint)
            usage_stats.append({
                "device": partition.device,
                "mountpoint": partition.mountpoint,
                "total_gb": round(usage.total / (1024 ** 3), 2),
                "used_gb": round(usage.used / (1024 ** 3), 2),
                "free_gb": round(usage.free / (1024 ** 3), 2),
                "percent": usage.percent
            })
        except PermissionError:
            continue
    return usage_stats

def get_memory_usage() -> dict:
    """Returns memory usage statistics."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024 ** 3), 2),
        "available_gb": round(vm.available / (1024 ** 3), 2),
        "used_gb": round(vm.used / (1024 ** 3), 2),
        "percent": vm.percent
    }

def get_cpu_usage() -> dict:
    """Returns CPU usage statistics."""
    return {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "cpu_count": psutil.cpu_count(),
        "cpu_freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None
    }

def list_processes(sort_by: str = "cpu", top_n: int = 10) -> list[dict]:
    """
    Lists top resource-consuming processes.

    Args:
        sort_by: 'cpu' or 'memory'
        top_n: Number of processes to return
    """
    processes = []
    for proc in psutil.process_iter(['pid', 'name', 'username', 'cpu_percent', 'memory_percent']):
        try:
            processes.append(proc.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    if sort_by == "memory":
        key = "memory_percent"
    else:
        key = "cpu_percent"

    # Sort descending
    processes.sort(key=lambda p: p.get(key, 0) or 0, reverse=True)
    return processes[:top_n]

def check_network() -> dict:
    """Checks network connectivity and basic info."""
    try:
        # Check internet connectivity
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        internet_connected = True
    except OSError:
        internet_connected = False

    net_io = psutil.net_io_counters()

    return {
        "internet_connected": internet_connected,
        "bytes_sent_mb": round(net_io.bytes_sent / (1024**2), 2),
        "bytes_recv_mb": round(net_io.bytes_recv / (1024**2), 2)
    }
