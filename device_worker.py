"""Keep native device calls outside the GUI so stalled drivers can be terminated."""
from __future__ import annotations

import json
import multiprocessing
import queue
import threading
import time
from pathlib import Path

from gui_backend import DeviceBackend
from quiz_core import QuizError

DEVICE_SHUTDOWN_GRACE_SECONDS = 5
PROCESS_EXIT_TIMEOUT_SECONDS = 2
WORKER_POLL_SECONDS = 0.05


class _ProcessFlag:
    def __init__(self, context):
        # No shared lock may be left held when the driver process is terminated.
        self.value = context.RawValue("b", False)

    def is_set(self):
        return bool(self.value.value)

    def set(self):
        self.value.value = True

    def clear(self):
        self.value.value = False


class _WorkerState:
    def __init__(self, context=None):
        def flag():
            return threading.Event() if context is None else _ProcessFlag(context)
        self.cancelled = flag()
        self.alive = flag()
        self.preview_enabled = flag()
        self.busy = flag()
        self.stop_requested = flag()
        self.alive.set()


class WorkerControls:
    def __init__(self, bridge, backend_factory=DeviceBackend, *, state=None, commands=None):
        self.bridge = bridge
        self.backend_factory = backend_factory
        self._state = state if state is not None else _WorkerState()
        self._is_process_worker = state is not None
        self.queue = commands if commands is not None else queue.Queue()
        self.cancelled = self._state.cancelled
        self.alive = self._state.alive
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True, name="dhxy-device-worker")
        self.thread.start()

    @property
    def busy(self):
        return self._state.busy.is_set()

    @busy.setter
    def busy(self, value):
        (self._state.busy.set if value else self._state.busy.clear)()

    @property
    def preview_enabled(self):
        return self._state.preview_enabled.is_set()

    @preview_enabled.setter
    def preview_enabled(self, value):
        (self._state.preview_enabled.set if value else self._state.preview_enabled.clear)()

    @property
    def stop_requested(self):
        return self._state.stop_requested.is_set()

    @stop_requested.setter
    def stop_requested(self, value):
        (self._state.stop_requested.set if value else self._state.stop_requested.clear)()

    def submit(self, command: str, **arguments) -> bool:
        with self._lock:
            if self.busy or self.stop_requested or not self.alive.is_set():
                return False
            self.busy = True
            self.cancelled.clear()
            self.queue.put((command, arguments))
            return True

    def pause_preview(self):
        self.preview_enabled = False

    def resume_preview(self):
        self.preview_enabled = True

    def stop(self):
        """Stop the current task, keeping the connection and preview."""
        with self._lock:
            if not self.busy or self.stop_requested:
                return
            self.cancelled.set()
        self.bridge.message.emit("stop_requested", None)

    def disconnect(self):
        with self._lock:
            if self.stop_requested or not self.alive.is_set():
                return
            self.stop_requested = True
            self.cancelled.set()
            self.preview_enabled = False
            self.queue.put(("disconnect", {}))
        self.bridge.message.emit("stop_requested", None)

    def shutdown(self):
        with self._lock:
            if not self.alive.is_set():
                return
            self.cancelled.set()
            self.preview_enabled = False
            self.alive.clear()
            self.queue.put(("exit", {}))


class _ProcessBridge:
    def __init__(self, connection):
        self.message = self
        self.connection = connection

    def emit(self, kind, payload):
        self.connection.send((kind, payload))


def _run_device(commands, connection, state, backend_factory):
    from gui_app import DeviceWorker
    worker = DeviceWorker(_ProcessBridge(connection), backend_factory,
                          state=state, commands=commands)
    worker.thread.join()


def release_terminated_device_lock(path: Path, pid: int):
    """Call only after the owning device process has been confirmed dead."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except (OSError, ValueError) as exc:
        raise QuizError("设备进程已退出，但无法核对设备锁；请确认其他助手已停止后手动检查。") from exc
    if not isinstance(data, dict) or type(data.get("pid")) is not int or data["pid"] != pid:
        raise QuizError("设备锁不属于刚退出的设备进程，已保留；请检查是否有其他助手运行。")
    try:
        path.unlink()
    except OSError as exc:
        raise QuizError("设备进程已退出，但设备锁无法删除；请检查文件权限。") from exc


class ProcessDeviceWorker(WorkerControls):
    def __init__(self, bridge, backend_factory=DeviceBackend):
        self.context = multiprocessing.get_context("spawn")
        self.process = None
        self._device_lock_path = None
        super().__init__(bridge, backend_factory, state=_WorkerState(self.context),
                         commands=self.context.Queue())

    def _forward(self, kind, payload):
        if kind == "device_lock":
            self._device_lock_path = Path(payload)
            return
        if kind == "worker_stopped":
            return
        with self._lock:
            if kind in ("done", "error"):
                self.busy = False
                if not self.stop_requested and self.alive.is_set():
                    self.cancelled.clear()
            elif kind == "disconnected":
                self.stop_requested = False
                self._device_lock_path = None
        self.bridge.message.emit(kind, payload)

    def _terminate(self, process):
        process.terminate()
        process.join(PROCESS_EXIT_TIMEOUT_SECONDS)
        if process.is_alive():
            process.kill()
            process.join(PROCESS_EXIT_TIMEOUT_SECONDS)
        if process.is_alive():
            raise QuizError("设备进程未能退出，保留设备锁且不允许重新连接。")

    def _release_process(self, process):
        if process.pid is None:
            return
        if process.is_alive():
            self._terminate(process)
        if self._device_lock_path is not None:
            try:
                release_terminated_device_lock(self._device_lock_path, process.pid)
            except QuizError as exc:
                self.bridge.message.emit("error", ("disconnect", str(exc)))
            self._device_lock_path = None

    def _serve(self):
        receiver, sender = self.context.Pipe(duplex=False)
        process = self.context.Process(target=_run_device,
                                       args=(self.queue, sender, self._state, self.backend_factory),
                                       daemon=True, name="dhxy-device")
        self.process = process
        deadline = None
        forced = False
        try:
            process.start()
            sender.close()
            while True:
                if self.stop_requested or not self.alive.is_set():
                    if deadline is None:
                        deadline = time.monotonic() + DEVICE_SHUTDOWN_GRACE_SECONDS
                    if time.monotonic() >= deadline:
                        self._terminate(process)
                        forced = True
                        break
                else:
                    deadline = None
                if receiver.poll(WORKER_POLL_SECONDS):
                    try:
                        kind, payload = receiver.recv()
                    except EOFError:
                        break
                    self._forward(kind, payload)
                elif not process.is_alive():
                    break
            process.join(PROCESS_EXIT_TIMEOUT_SECONDS)
            if process.is_alive():
                self._terminate(process)
                forced = True
            return forced
        finally:
            try:
                self._release_process(process)
            finally:
                sender.close()
                receiver.close()

    def _close_queue(self):
        self.queue.cancel_join_thread()
        self.queue.close()

    def _run(self):
        try:
            while self.alive.is_set():
                forced = self._serve()
                if not self.alive.is_set():
                    break
                with self._lock:
                    self._close_queue()
                    self.queue = self.context.Queue()
                    self.cancelled.set()
                    self.busy = False
                    self.preview_enabled = False
                    self.stop_requested = False
                self.bridge.message.emit("disconnected", {"forced": forced, "worker_exited": True})
        except Exception:
            self.cancelled.set()
            self.alive.clear()
            self.bridge.message.emit("error", ("disconnect", "设备进程异常，已停止后续操作；请重新打开助手。"))
        finally:
            with self._lock:
                self._close_queue()
                self.busy = False
                self.stop_requested = False
            self.bridge.message.emit("worker_stopped", None)
