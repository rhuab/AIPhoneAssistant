from unittest.mock import patch

import numpy as np

from phone_assistant.transcription.worker import TranscriptionWorkerSupervisor, WorkerRequest


class _FakeQueue:
    def __init__(self) -> None:
        self.items: list = []

    def put(self, item) -> None:
        self.items.append(item)

    def get_nowait(self):
        from queue import Empty

        if not self.items:
            raise Empty
        return self.items.pop(0)


class _FakeProcess:
    instances: list["_FakeProcess"] = []

    def __init__(self, target=None, args=None, daemon=None) -> None:
        self.target = target
        self.args = args
        self.daemon = daemon
        self._alive = False
        type(self).instances.append(self)

    def start(self) -> None:
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def join(self, timeout=None) -> None:
        _ = timeout
        self._alive = False

    def terminate(self) -> None:
        self._alive = False


class _FakeContext:
    def Queue(self):
        return _FakeQueue()

    def Process(self, target=None, args=None, daemon=None):
        return _FakeProcess(target=target, args=args, daemon=daemon)


def test_submit_and_restart_if_needed_restart_after_stop():
    with patch("phone_assistant.transcription.worker.mp.get_context", return_value=_FakeContext()):
        _FakeProcess.instances = []
        supervisor = TranscriptionWorkerSupervisor({"asr": {}, "app": {}})
        supervisor.start()
        assert supervisor.is_alive()
        supervisor.stop()
        assert not supervisor.is_alive()
        request = WorkerRequest("req-1", np.ones(8, dtype=np.float32), True, ["Kubernetes"])
        supervisor.submit(request)
        assert supervisor.is_alive()
        assert supervisor._request_queue.items[-1] is request
        supervisor.stop()
        supervisor.restart_if_needed()
        assert supervisor.is_alive()
        assert len(_FakeProcess.instances) == 3
        assert supervisor.poll() is None
