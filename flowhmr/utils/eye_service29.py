"""Queue local eye passes in FlowHMR's existing job worker.

The job lock protects transitions only. Inference never holds it. A new request
gets a new token, so a stopped worker cannot publish into a re-enabled task.
"""

import traceback
from pathlib import Path


class InterruptedEyePass(Exception):
    pass


class EyeTasks:
    def __init__(self, jobs, lock, queue, directory, members, persist):
        self.jobs = jobs
        self.lock = lock
        self.queue = queue
        self.directory = directory
        self.members = members
        self.persist = persist
        self.pending = {}
        self.running = set()
        self.state = {}

    def busy_locked(self, jid):
        return jid in self.pending or jid in self.running

    def _queue(self, row):
        jid = row["id"]
        if jid in self.pending:
            return
        token = object()
        self.pending[jid] = token
        self.state[jid] = dict(status="queued", progress=0, message="等待眼球追踪")
        self.queue.put(("eye29", (jid, token)))

    def after_motion(self, jid):
        with self.lock:
            row = self.jobs.get(jid)
            if row and row["status"] == "done" and row["params"].get("eye_tracking", False):
                self._queue(row)

    def forget_locked(self, jid):
        self.state.pop(jid, None)

    def run(self, task):
        jid, token = task

        def check():
            if self.pending.get(jid) is not token:
                raise InterruptedEyePass()

        def progress(i, n):
            with self.lock:
                check()
                self.state[jid] = dict(
                    status="running",
                    progress=int(100 * i / max(n, 1)),
                    message=f"正在识别双眼 · {i} / {n} 帧",
                )

        with self.lock:
            if self.pending.get(jid) is not token:
                return
            self.running.add(jid)
            job = dict(self.jobs[jid])
        try:
            from . import eye_runtime29 as processor

            d = Path(self.directory(jid))
            progress(0, job.get("num_frames") or 1)
            cached = processor.cached(d, job)
            result = cached or processor.analyze(d, job, progress)
            with self.lock:
                check()
                if cached is None:
                    processor.save(d, job, result)
                self.state.pop(jid, None)
        except InterruptedEyePass:
            pass
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            with self.lock:
                if self.pending.get(jid) is token:
                    message = (
                        str(exc)[:150]
                        if isinstance(exc, ValueError)
                        else "眼球识别未完成，请重试或检查动捕数据"
                    )
                    self.state[jid] = dict(status="unavailable", message=message)
        finally:
            with self.lock:
                self.running.discard(jid)
                if self.pending.get(jid) is token:
                    self.pending.pop(jid, None)

    def _describe(self, row, enabled):
        jid = row["id"]
        if not enabled:
            return dict(id=jid, status="off")
        if jid in self.pending:
            return dict(id=jid, **self.state.get(jid, dict(status="running")))
        from . import eye_runtime29 as processor

        track = processor.cached(Path(self.directory(jid)), row)
        if track is not None:
            if track["count"]:
                return dict(id=jid, status="ready", track=track)
            return dict(id=jid, status="empty", message="没有清晰的眼部画面，眼球保持默认朝向")
        if jid in self.state:
            return dict(id=jid, **self.state[jid])
        return dict(id=jid, status="unavailable", message="没有匹配的眼球轨道，请重新追踪")

    def request(self, jid, enabled=None):
        with self.lock:
            row = self.jobs.get(jid)
            if row is None:
                raise KeyError(jid)
            rows = self.members(jid) or [row]
            if any(m["status"] != "done" for m in rows):
                raise ValueError("请等动作生成完成后再追踪眼球")
            if enabled is not None:
                for member in rows:
                    mid = member["id"]
                    if bool(member["params"].get("eye_tracking")) != enabled:
                        previous = member["params"]
                        member["params"] = {**previous, "eye_tracking": enabled}
                        try:
                            self.persist(member)
                        except Exception:
                            member["params"] = previous
                            raise
                    if not enabled:
                        self.pending.pop(mid, None)
                        self.state.pop(mid, None)
                    elif mid not in self.pending and self._describe(member, True)["status"] not in (
                        "ready",
                        "empty",
                    ):
                        self._queue(member)
            people = [self._describe(m, bool(m["params"].get("eye_tracking"))) for m in rows]
            busy = any(m["id"] in self.pending for m in rows)
            if busy:
                # Polling must not repeatedly transfer long tracks of finished people.
                for person in people:
                    person.pop("track", None)
            return dict(enabled=any(m["params"].get("eye_tracking") for m in rows), busy=busy, people=people)
