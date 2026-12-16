"""A bounded queue with a single in-flight question per private conversation."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Condition, Timer
from time import monotonic


@dataclass
class Question:
    session: tuple
    message_id: str
    text: str
    received: float = field(default_factory=monotonic)
    notice: Timer | None = None
    action_id: str = ""

    @property
    def key(self):
        # Event retries can arrive while the original question is still running.
        return self.session[0], ("card:" + self.action_id if self.action_id else self.message_id)

    def finish_notice(self):
        if self.notice:
            self.notice.cancel()
            # A notice in flight must finish before we send the final answer.
            self.notice.join()


class SessionInbox:
    """Dispatch the oldest runnable item. A busy user never occupies a second worker."""

    def __init__(self, notify=None, delay=0.45, capacity=32):
        self._notify = notify
        self._delay = delay
        self._capacity = capacity
        self._condition = Condition()
        self._waiting = {}
        self._active = {}
        self._seen = OrderedDict()

    def _schedule_notice(self, item):
        if self._notify and not item.action_id:
            remaining = self._delay - (monotonic() - item.received)
            item.notice = Timer(max(0, remaining), self._notify, args=(item.message_id, item.received))
            item.notice.daemon = True
            item.notice.start()

    def put(self, item):
        with self._condition:
            if (item.key in self._seen or item.key in self._waiting
                    or item.key in self._active.values()):
                return False
            if len(self._waiting) >= self._capacity:
                # Reject dispatch instead of acknowledging an event we cannot handle.
                raise RuntimeError("Feishu message queue is full.")
            if item.session not in self._active and not any(
                queued.session == item.session for queued in self._waiting.values()
            ):
                self._schedule_notice(item)
            self._waiting[item.key] = item
            self._condition.notify()
            return True

    def get(self):
        with self._condition:
            while True:
                for item in self._waiting.values():
                    if item.session not in self._active:
                        self._active[item.session] = item.key
                        return self._waiting.pop(item.key)
                self._condition.wait()

    def task_done(self, item):
        with self._condition:
            self._active.pop(item.session)
            self._seen[item.key] = None
            if len(self._seen) > 1024:
                self._seen.popitem(last=False)
            for queued in self._waiting.values():
                if queued.session == item.session:
                    self._schedule_notice(queued)
                    break
            self._condition.notify_all()

    def qsize(self):
        with self._condition:
            return len(self._waiting)

    def empty(self):
        return self.qsize() == 0
