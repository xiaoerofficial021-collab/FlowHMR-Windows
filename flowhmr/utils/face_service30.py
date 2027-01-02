"""Two opt-ins. Use one local analysis pass when requested together.
Tokens belong to one person and one channel. A cancelled pass cannot publish
into a later request, even if a switch is turned off and on at the same frame.
"""

from pathlib import Path
import traceback
from .face_signal30 import OPTIONS, PARTS
from . import face_runtime30 as processor


class Stopped(Exception):
    pass


class FaceTasks:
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
        return jid in self.running or any((jid, p) in self.pending for p in PARTS)

    def forget_locked(self, jid):
        for p in PARTS:
            self.state.pop((jid, p), None)
            self.pending.pop((jid, p), None)

    def _schedule(self, jid, parts):
        ticket = {}
        for p in parts:
            pair = (jid, p)
            if pair in self.pending:
                continue
            self.pending[pair] = ticket[p] = object()
            self.state[pair] = dict(status="queued", progress=0, message="等待面部识别")
        if ticket:
            self.queue.put(("face30", (jid, ticket)))

    def after_motion_locked(self, jid):
        row = self.jobs.get(jid)
        if row and row["status"] == "done":
            self._schedule(jid, [p for p, k in zip(PARTS, OPTIONS) if row["params"].get(k)])

    def run(self, payload):
        jid, ticket = payload

        def active(part):
            return self.pending.get((jid, part)) is ticket[part]

        def progress(i, n):
            with self.lock:
                parts = [p for p in ticket if active(p)]
                if not parts:
                    raise Stopped()
                for p in parts:
                    self.state[jid, p] = dict(
                        status="running",
                        progress=round(100 * i / max(1, n)),
                        message=f"正在识别 · {i} / {n} 帧",
                    )

        with self.lock:
            parts = [p for p in ticket if active(p)]
            if not parts:
                return
            self.running.add(jid)
            job = dict(self.jobs[jid])
        try:
            d = Path(self.directory(jid))
            progress(0, job.get("num_frames") or 1)
            missing = [p for p in parts if processor.cached(d, job, p) is None]
            results = processor.analyze(d, job, missing, progress) if missing else {}
            with self.lock:
                for p in parts:
                    if not active(p):
                        continue
                    if p in results:
                        processor.save(d, job, p, results[p])
                    self.state.pop((jid, p), None)
        except Stopped:
            pass
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            message = str(exc)[:150] if isinstance(exc, ValueError) else "面部识别未完成，请检查原片后重试"
            with self.lock:
                for p in parts:
                    if active(p):
                        self.state[jid, p] = dict(status="unavailable", message=message)
        finally:
            with self.lock:
                self.running.discard(jid)
                for p in ticket:
                    if active(p):
                        self.pending.pop((jid, p), None)

    def _change(self, rows, update):
        # Apply an option to all people in the selected scene, preserving other
        # options. Roll the metadata back if a local write fails halfway.
        changed = []
        try:
            for row in rows:
                prior = row["params"]
                if any(bool(prior.get(k, False)) != v for k, v in update.items()):
                    changed.append((row, prior))
                    row["params"] = {**prior, **update}
                    self.persist(row)
        except Exception:
            for row, prior in reversed(changed):
                row["params"] = prior
                try:
                    self.persist(row)
                except OSError:
                    pass
            raise
        for row in rows:
            jid = row["id"]
            missing = []
            for p, k in zip(PARTS, OPTIONS):
                if not row["params"].get(k):
                    self.pending.pop((jid, p), None)
                    self.state.pop((jid, p), None)
                elif (jid, p) not in self.pending and processor.cached(
                    Path(self.directory(jid)), row, p
                ) is None:
                    missing.append(p)
            self._schedule(jid, missing)

    def request(self, jid, update=None):
        with self.lock:
            parent = self.jobs.get(jid)
            if parent is None:
                raise KeyError(jid)
            rows = self.members(jid) or [parent]
            if any(m["status"] != "done" for m in rows):
                raise ValueError("请等动作生成完成后再补算")
            if update is not None:
                self._change(rows, update)
            enabled = {p: any(bool(m["params"].get(k)) for m in rows) for p, k in zip(PARTS, OPTIONS)}
            busy = any((m["id"], p) in self.pending for m in rows for p in PARTS)
            snapshots = []
            for row in rows:
                mid = row["id"]
                states = {}
                for p, k in zip(PARTS, OPTIONS):
                    if not row["params"].get(k):
                        states[p] = dict(status="off")
                    elif (mid, p) in self.state:
                        states[p] = dict(self.state[mid, p])
                    else:
                        states[p] = dict(status="ready", progress=100)
                snapshots.append((dict(row), Path(self.directory(mid)), states))
        people = []
        for row, d, states in snapshots:
            member = dict(id=row["id"], states=states, tracks={})
            # Poll responses stay small while another actor is processing.
            if not busy:
                for p in PARTS:
                    if states[p]["status"] == "off":
                        continue
                    track = processor.cached(d, row, p)
                    if track is None:
                        if states[p]["status"] != "unavailable":
                            states[p] = dict(status="unavailable", message="没有匹配的轨道，请重试")
                    elif not track["count"]:
                        states[p] = dict(
                            status="empty",
                            message="没有看清眼睑，保留默认眼位"
                            if p == "eyelids"
                            else "没有看清表情，保留默认表情",
                        )
                    else:
                        member["tracks"][p] = track
                        states[p] = dict(status="ready", progress=100)
            people.append(member)
        return dict(enabled=enabled, busy=busy, people=people)
