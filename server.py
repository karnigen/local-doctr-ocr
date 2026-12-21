import hashlib
import importlib.metadata
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from pathlib import Path


IDLE_SECONDS = 300
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
PROJECT_DIR = Path(__file__).resolve().parent


class ServerDisconnectedError(RuntimeError):
    pass


def load_predictor(config_path: Path):
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    cache_dir = Path(config["cache_dir"]).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_DIR / cache_dir
    os.environ["HF_HOME"] = str(cache_dir / "huggingface")
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "huggingface" / "hub")
    os.environ["DOCTR_CACHE_DIR"] = str(cache_dir / "doctr")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")

    import torch
    from doctr.models import from_hub, ocr_predictor

    device = config["device"]
    if device not in ("cuda", "cpu"):
        raise ValueError(f"Unsupported device: {device!r}; use 'cuda' or 'cpu'")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; check the NVIDIA driver and PyTorch installation")
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    detection = from_hub(config["models"]["detection"])
    recognition = from_hub(config["models"]["recognition"])
    predictor = ocr_predictor(
        det_arch=detection,
        reco_arch=recognition,
        pretrained=False,
        pretrained_backbone=False,
        reco_bs=config["recognition_batch_size"],
    ).to(device)
    info = {
        "version": importlib.metadata.version("python-doctr"),
        "detection_model": config["models"]["detection"],
        "recognition_model": config["models"]["recognition"],
    }
    return predictor, info


def recognize(predictor, info: dict, image_path: Path) -> dict:
    from doctr.io import DocumentFile

    document = (
        DocumentFile.from_pdf(str(image_path))
        if image_path.suffix.lower() == ".pdf"
        else DocumentFile.from_images(str(image_path))
    )
    result = predictor(document)
    exported = result.export()
    exported["doctr_info"] = info
    return {"rendered": result.render(), "exported": exported}


def recognize_once(config_path: Path, image_path: Path) -> dict:
    predictor, info = load_predictor(config_path)
    return recognize(predictor, info, image_path)


def runtime_paths(config_path: Path) -> tuple[Path, Path, Path]:
    directory = Path(tempfile.gettempdir()) / f"scantailor-doctr-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    metadata = directory.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise RuntimeError(f"Unsafe docTR runtime directory: {directory}")
    identity = hashlib.sha256(str(config_path).encode("utf-8")).hexdigest()[:20]
    return directory / f"{identity}.sock", directory / f"{identity}.lock", directory / f"{identity}.log"


def send_request(socket_path: Path, request: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(str(socket_path))
        connection.sendall(json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n")
        with connection.makefile("rb") as stream:
            data = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not data or len(data) > MAX_MESSAGE_BYTES or not data.endswith(b"\n"):
        raise ServerDisconnectedError("The docTR server returned an incomplete or oversized response.")
    response = json.loads(data)
    if not response.get("ok"):
        raise RuntimeError(response.get("error", "The docTR server returned an invalid response."))
    return response


def ensure_server(config_path: Path, client_pid: int) -> Path:
    import fcntl

    socket_path, lock_path, log_path = runtime_paths(config_path)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            send_request(socket_path, {"command": "ping", "client_pid": client_pid})
            return socket_path
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError, ServerDisconnectedError):
            pass
        if socket_path.exists():
            metadata = socket_path.lstat()
            if not stat.S_ISSOCK(metadata.st_mode) or metadata.st_uid != os.getuid():
                raise RuntimeError(f"Refusing to remove an unsafe docTR socket: {socket_path}")
            socket_path.unlink()
        descriptor = os.open(log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "ab") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--serve", str(config_path)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                close_fds=True,
            )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"The docTR server failed to start; see {log_path}.")
            try:
                send_request(socket_path, {"command": "ping", "client_pid": client_pid})
                return socket_path
            except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError, ServerDisconnectedError):
                time.sleep(0.05)
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise RuntimeError(f"The docTR server did not start in time; see {log_path}.")


def request_ocr(config_path: Path, image_path: Path, client_pid: int) -> dict:
    fingerprint = hashlib.sha256(config_path.read_bytes()).hexdigest()
    request = {
        "command": "recognize",
        "client_pid": client_pid,
        "config_fingerprint": fingerprint,
        "image": str(image_path),
    }
    socket_path = ensure_server(config_path, client_pid)
    try:
        response = send_request(socket_path, request)
    except (FileNotFoundError, ConnectionRefusedError):
        response = send_request(ensure_server(config_path, client_pid), request)
    return response["result"]


def stop_server(config_path: Path, client_pid: int) -> str:
    if os.name != "posix":
        return "The shared docTR server is not used on this platform."
    import fcntl

    socket_path, lock_path, _ = runtime_paths(config_path)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            inode = socket_path.lstat().st_ino
            message = send_request(socket_path, {"command": "stop", "client_pid": client_pid})["message"]
        except (FileNotFoundError, ConnectionRefusedError):
            return "The docTR server is not running."
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if socket_path.lstat().st_ino != inode:
                    return message
            except FileNotFoundError:
                return message
            time.sleep(0.05)
    raise RuntimeError("The docTR server did not stop in time.")


class OcrServer:
    def __init__(self, config_path: Path, socket_path: Path, idle_seconds: float = IDLE_SECONDS):
        self.config_path = config_path
        self.socket_path = socket_path
        self.config_fingerprint = hashlib.sha256(config_path.read_bytes()).hexdigest()
        self.idle_seconds = idle_seconds
        self.clients: dict[int, int | None] = {}
        self.had_clients = False
        self.active = 0
        self.pending = 0
        self.last_activity = time.monotonic()
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.predictor = None
        self.info = None
        self.stopping = False

    def register_client(self, pid: int) -> None:
        if not isinstance(pid, int) or pid <= 1:
            raise ValueError("Invalid docTR client process.")
        if pid not in self.clients:
            os.kill(pid, 0)
            self.clients[pid] = os.pidfd_open(pid) if hasattr(os, "pidfd_open") else None
        self.had_clients = True

    def prune_clients(self) -> None:
        import select

        for pid, descriptor in list(self.clients.items()):
            try:
                if descriptor is not None:
                    alive = not select.select([descriptor], [], [], 0)[0]
                else:
                    os.kill(pid, 0)
                    alive = True
            except ProcessLookupError:
                alive = False
            if not alive:
                if descriptor is not None:
                    os.close(descriptor)
                del self.clients[pid]

    def handle(self, request: dict) -> dict:
        command = request.get("command")
        with self.lock:
            self.prune_clients()
            if self.stopping:
                raise RuntimeError("The docTR server is stopping; retry the request.")
            if command == "ping":
                if "client_pid" in request:
                    self.register_client(request["client_pid"])
                    self.last_activity = time.monotonic()
                return {"ok": True}
            if command == "stop":
                pid = request.get("client_pid")
                if self.active or any(client != pid for client in self.clients):
                    raise RuntimeError("docTR is in use by another request or ScanTailor instance.")
                self.stopping = True
                return {"ok": True, "message": "The docTR server was stopped."}
            if command != "recognize":
                raise ValueError("Unknown docTR server command.")
            if request.get("config_fingerprint") != self.config_fingerprint:
                raise RuntimeError("docTR configuration changed; stop the server before retrying.")
            self.register_client(request.get("client_pid"))
            self.active += 1
        try:
            with self.inference_lock:
                if hashlib.sha256(self.config_path.read_bytes()).hexdigest() != self.config_fingerprint:
                    raise RuntimeError("docTR configuration changed; stop the server before retrying.")
                if self.predictor is None:
                    self.predictor, self.info = load_predictor(self.config_path)
                    if hashlib.sha256(self.config_path.read_bytes()).hexdigest() != self.config_fingerprint:
                        self.predictor = None
                        self.info = None
                        raise RuntimeError("docTR configuration changed; stop the server before retrying.")
                result = recognize(self.predictor, self.info, Path(request["image"]))
            return {"ok": True, "result": result}
        finally:
            with self.lock:
                self.active -= 1
                self.last_activity = time.monotonic()

    def handle_connection(self, connection: socket.socket) -> None:
        try:
            with connection:
                try:
                    connection.settimeout(10)
                    with connection.makefile("rb") as stream:
                        data = stream.readline(MAX_MESSAGE_BYTES + 1)
                    connection.settimeout(None)
                    if not data or len(data) > MAX_MESSAGE_BYTES or not data.endswith(b"\n"):
                        raise ValueError("Invalid docTR request.")
                    response = self.handle(json.loads(data))
                    connection.sendall(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as error:
                    traceback.print_exc()
                    try:
                        connection.sendall(json.dumps({"ok": False, "error": str(error)}).encode("utf-8") + b"\n")
                    except OSError:
                        pass
        finally:
            with self.lock:
                self.pending -= 1

    def serve(self) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(self.socket_path))
            os.chmod(self.socket_path, 0o600)
            inode = self.socket_path.lstat().st_ino
            listener.listen()
            listener.settimeout(1)
            try:
                while True:
                    with self.lock:
                        self.prune_clients()
                        if self.stopping or (
                            self.pending == self.active
                            and (
                                (self.had_clients and not self.clients)
                                or (
                                    not self.pending
                                    and time.monotonic() - self.last_activity >= self.idle_seconds
                                )
                            )
                        ):
                            break
                    try:
                        connection, _ = listener.accept()
                    except socket.timeout:
                        continue
                    with self.lock:
                        self.pending += 1
                    threading.Thread(target=self.handle_connection, args=(connection,), daemon=True).start()
            finally:
                if self.socket_path.exists() and self.socket_path.lstat().st_ino == inode:
                    self.socket_path.unlink()
                for descriptor in self.clients.values():
                    if descriptor is not None:
                        os.close(descriptor)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--serve":
        raise SystemExit("Internal docTR server entry point.")
    config = Path(sys.argv[2]).resolve()
    socket_file, _, _ = runtime_paths(config)
    OcrServer(config, socket_file).serve()
