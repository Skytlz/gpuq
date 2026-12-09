"""Training curves: reading the scalars a job records (used by ``gpuq metrics`` and the app).

A job's numbers are in files (see gpuq/metrics.py for where and why): TensorBoard event
files its processes write, found through ``<gpuq home>/metrics/<job>.sources``, and the
``<job>.<pid>.jsonl`` files of ``gpuq.metrics.log()``. This module reads them. It never
runs inside a training process and never touches the queue database: callers pass the
job's start and end times from its row. Standard library only.

The pieces, from the bottom up:

* ``read_tb(path, offset=0, plugins=None)`` and ``read_jsonl(path, offset=0)`` read one
  file from ``offset`` on and return ``(records, new_offset)``. A record is
  ``(tag, step, wall_time, value)``; ``new_offset`` is just past the last complete record,
  so a record still being written is left for the next call. Malformed records are
  skipped. Event files are decoded by hand (TFRecord framing, then the few protobuf
  fields needed; CRCs are not checked) and only scalars are kept: ``simple_value`` (what
  torch and tensorboardX write) and one-element tensors of the "scalars" plugin or of no
  plugin (what TF2/Keras write). Histograms, images, text, ... are skipped.
* ``job_sources(job_id, start_ts=None, end_ts=None)`` lists a job's files as ``Source``
  ``(kind, path, label)``: the event files in its sources file, those in its ``--tb``
  folders (and their subfolders) created while it ran, and its ``.jsonl`` files. When
  the event files are in more than one folder, ``label`` is the folder (relative to the
  folders' common parent) and goes before the file's tags: ``train/epoch_loss``.
* ``Curves(job_id, start_ts=None, end_ts=None)`` is the per-job reader of the app and
  the CLI. ``refresh()`` looks for the job's files again and reads what is new in each;
  ``tags()``, ``series(tag)``, ``summary(tag)``, ``sources()``, ``last_step`` and
  ``last_wall`` give what was read. Each tag is one series, merged from all files
  (a restarted writer's new file continues the same curve), sorted by step.
* ``downsample(points, max_points)`` and ``smooth(values, weight)`` (TensorBoard's
  smoothing) prepare a series for drawing.

Threads: ``refresh()`` may run in a background thread while another thread reads. It
builds the new data aside and swaps it in at the end (a ``Snapshot``, never changed
after); concurrent ``refresh()`` calls wait for each other. Each read method looks at
the snapshot of the moment; ``snapshot()`` gives one to read several things that must
agree (a tag list and its series).
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from operator import itemgetter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from . import metrics

Record = Tuple[str, int, float, float]  # (tag, step, wall_time, value)
Point = Tuple[int, float, float]  # (step, value, wall_time)

EVENT_FILE_PREFIX = "events.out.tfevents."

# A --tb folder's event files count for a job if they were created from this long before
# it started (clocks, and the epoch in a file name is whole seconds) to its end.
TBDIR_SLACK_S = 60.0

# At most this many folders of a --tb folder's tree are searched, and hidden ones (.git,
# .venv) are skipped: `--tb .` must not walk a whole project at every refresh.
MAX_TBDIR_FOLDERS = 2000

_CHUNK = 8 * 2**20  # files are read this much at a time


class Source(NamedTuple):
    kind: str  # "tb" (a TensorBoard event file) or "jsonl" (a file of gpuq.metrics.log())
    path: str
    label: str  # goes before the file's tags ("train" makes "train/loss"); "" for none


class SourceState(NamedTuple):
    kind: str
    path: str
    label: str
    exists: bool
    points: int  # read from it so far


class Summary(NamedTuple):
    count: int
    first_step: int
    last_step: int
    last_value: float  # of the last point (highest step; latest of the same step)
    min: Optional[float]  # over the finite values; None if there is none
    max: Optional[float]


# ------------------------------------------------------------ event files


class _Bad(Exception):
    """A malformed protobuf message."""


_MALFORMED = (_Bad, IndexError, ValueError, OverflowError, struct.error)

_U64 = struct.Struct("<Q").unpack_from
_F64 = struct.Struct("<d").unpack_from
_F32 = struct.Struct("<f").unpack_from
_TOP_BIT = 1 << 63

# dtype -> (struct format of one element in tensor_content, field of TensorProto that holds
# the values otherwise). The 16-bit types keep their bits in an int32 in half_val (13).
_DTYPES = {
    1: ("<f", 5),  # DT_FLOAT: float_val
    2: ("<d", 6),  # DT_DOUBLE: double_val
    3: ("<i", 7),  # DT_INT32: int_val
    9: ("<q", 10),  # DT_INT64: int64_val
    10: ("<?", 11),  # DT_BOOL: bool_val
    19: ("<e", 13),  # DT_HALF: half_val
    14: ("bf16", 13),  # DT_BFLOAT16: half_val; the top half of a float32
}
_VAL_FIELDS = frozenset(f for _fmt, f in _DTYPES.values())


def _varint(buf, p, end):
    """The varint at ``buf[p]`` (not reaching ``end``) and the position after it."""
    value = shift = 0
    while p < end:
        c = buf[p]
        p += 1
        value |= (c & 0x7F) << shift
        if c < 0x80:
            return value, p
        shift += 7
        if shift > 63:
            break
    raise _Bad("varint")


def _skip(buf, p, end, wire_type):
    """The position after the field whose value starts at ``p``."""
    if wire_type == 0:
        _v, p = _varint(buf, p, end)
    elif wire_type == 1:
        p += 8
    elif wire_type == 2:
        size, p = _varint(buf, p, end)
        p += size
    elif wire_type == 5:
        p += 4
    else:  # 3 and 4 (groups) are not used by these messages; 6 and 7 don't exist
        raise _Bad("wire type %d" % wire_type)
    if p > end:
        raise _Bad("field past the end")
    return p


def _parse_tb(buf, out, plugins, names) -> int:
    """Decode the complete TFRecords at the start of ``buf`` into ``out``; returns the
    bytes they take. A record: uint64 length, uint32 CRC of it, the data, uint32 CRC."""
    n = len(buf)
    p = 0
    while p + 12 <= n:
        end = p + 12 + _U64(buf, p)[0]
        if end + 4 > n:
            break
        mark = len(out)
        try:
            _event(buf, p + 12, end, out, plugins, names)
        except _MALFORMED:
            del out[mark:]  # nothing from a malformed record
        p = end + 4
    return p


def _event(buf, p, end, out, plugins, names):
    """An Event: wall_time (1, double), step (2, int64), summary (5)."""
    wall = 0.0
    step = 0
    summaries = []
    while p < end:
        key = buf[p]
        p += 1
        if key >= 0x80:
            key, p = _varint(buf, p - 1, end)
        if key == 0x09:  # wall_time
            if p + 8 > end:
                raise _Bad("wall_time")
            wall = _F64(buf, p)[0]
            p += 8
        elif key == 0x10:  # step
            step, p = _varint(buf, p, end)
            if step >= _TOP_BIT:
                step -= 1 << 64
        elif key == 0x2A:  # summary
            size, p = _varint(buf, p, end)
            summaries.append((p, p + size))
            p += size
            if p > end:
                raise _Bad("summary")
        else:  # file_version, graph_def, log_message, session_log, ...
            p = _skip(buf, p, end, key & 7)
    # (Read after the loop: the step may come after the summary.)
    for s, e in summaries:
        _summary(buf, s, e, step, wall, out, plugins, names)


def _summary(buf, p, end, step, wall, out, plugins, names):
    """A Summary: its values (1)."""
    while p < end:
        key = buf[p]
        p += 1
        if key >= 0x80:
            key, p = _varint(buf, p - 1, end)
        if key == 0x0A:
            size, p = _varint(buf, p, end)
            q = p + size
            if q > end:
                raise _Bad("value")
            _value(buf, p, q, step, wall, out, plugins, names)
            p = q
        else:
            p = _skip(buf, p, end, key & 7)


def _value(buf, p, end, step, wall, out, plugins, names):
    """A Summary.Value: tag (1), or node_name (7) in old TF1 files; simple_value (2, float);
    tensor (8); metadata (9). Images, histograms and audio (3 to 6) are not scalars."""
    tag = node = tensor = meta = None
    simple = None
    while p < end:
        key = buf[p]
        p += 1
        if key >= 0x80:
            key, p = _varint(buf, p - 1, end)
        if key == 0x15:  # simple_value
            if p + 4 > end:
                raise _Bad("simple_value")
            simple = _F32(buf, p)[0]
            p += 4
        elif (key & 7) == 2:
            size, p = _varint(buf, p, end)
            q = p + size
            if q > end:
                raise _Bad("field past the end")
            field = key >> 3
            if field == 1:
                tag = (p, q)
            elif field == 8:
                tensor = (p, q)
            elif field == 9:
                meta = (p, q)
            elif field == 7:
                node = (p, q)
            p = q
        else:
            p = _skip(buf, p, end, key & 7)
    if tag is None or tag[0] == tag[1]:
        tag = node
    if tag is None:
        return
    raw = buf[tag[0]:tag[1]]
    name = names.get(raw)
    if name is None:
        name = names[raw] = raw.decode("utf-8", "replace")
    plugin = _plugin_name(buf, meta[0], meta[1]) if meta is not None else None
    if plugin is not None:
        # TensorFlow 2 writes a tag's metadata with its first value only.
        plugins.setdefault(name, plugin)
    if simple is not None:
        out.append((name, step, wall, simple))
    elif tensor is not None:
        if plugin is None:
            plugin = plugins.get(name)
        if plugin is None or plugin == "scalars":
            x = _tensor_scalar(buf, tensor[0], tensor[1])
            if x is not None:
                out.append((name, step, wall, x))


def _plugin_name(buf, p, end):
    """SummaryMetadata.plugin_data (1) -> PluginData.plugin_name (1), or None."""
    data = None
    while p < end:
        key, p = _varint(buf, p, end)
        if key == 0x0A:
            size, p = _varint(buf, p, end)
            data = (p, p + size)
            p += size
            if p > end:
                raise _Bad("plugin_data")
        else:
            p = _skip(buf, p, end, key & 7)
    if data is None:
        return None
    p, end = data
    name = None
    while p < end:
        key, p = _varint(buf, p, end)
        if key == 0x0A:
            size, p = _varint(buf, p, end)
            if p + size > end:
                raise _Bad("plugin_name")
            name = buf[p:p + size].decode("utf-8", "replace")
            p += size
        else:
            p = _skip(buf, p, end, key & 7)
    return name


def _tensor_scalar(buf, p, end):
    """The value of a TensorProto holding exactly one number, or None. Fields: dtype (1),
    tensor_shape (2), tensor_content (4, raw little-endian), and the typed *_val fields,
    packed or not."""
    dtype = 0
    count = 1  # no shape: a scalar
    content = None
    first = {}  # *_val field -> (wire type, where its value starts)
    while p < end:
        key = buf[p]
        p += 1
        if key >= 0x80:
            key, p = _varint(buf, p - 1, end)
        if key == 0x08:
            dtype, p = _varint(buf, p, end)
        elif key == 0x12:
            size, p = _varint(buf, p, end)
            if p + size > end:
                raise _Bad("tensor_shape")
            count = _element_count(buf, p, p + size)
            p += size
        elif key == 0x22:
            size, p = _varint(buf, p, end)
            content = (p, p + size)
            p += size
            if p > end:
                raise _Bad("tensor_content")
        else:
            field = key >> 3
            if field in _VAL_FIELDS and field not in first:
                first[field] = (key & 7, p)
            p = _skip(buf, p, end, key & 7)
    kind = _DTYPES.get(dtype)
    if count != 1 or kind is None:
        return None
    fmt, field = kind
    if content is not None and content[0] < content[1]:
        s, e = content
        if fmt == "bf16":
            return _F32(b"\0\0" + buf[s:s + 2])[0] if e - s >= 2 else None
        if e - s < struct.calcsize(fmt):
            return None
        return float(struct.unpack_from(fmt, buf, s)[0])
    where = first.get(field)
    if where is None:
        return None
    wire_type, q = where
    stop = end
    if wire_type == 2:  # packed: the first element
        size, q = _varint(buf, q, end)
        stop = q + size
    if field == 5:
        if wire_type not in (2, 5) or q + 4 > stop:
            return None
        return _F32(buf, q)[0]
    if field == 6:
        if wire_type not in (2, 1) or q + 8 > stop:
            return None
        return _F64(buf, q)[0]
    if wire_type not in (2, 0) or q >= stop:
        return None
    v, _q = _varint(buf, q, stop)
    if field == 13:
        bits = v & 0xFFFF
        if fmt == "bf16":
            return _F32(struct.pack("<I", bits << 16))[0]
        return struct.unpack("<e", struct.pack("<H", bits))[0]
    if field == 11:
        return 1.0 if v else 0.0
    if v >= _TOP_BIT:  # a negative int32/int64
        v -= 1 << 64
    return float(v)


def _element_count(buf, p, end):
    """The number of elements of a TensorShapeProto: the product of its dims' sizes (2 ->
    size 1); None with unknown_rank (3) or an unknown (negative) size."""
    count = 1
    while p < end:
        key, p = _varint(buf, p, end)
        if key == 0x12:  # dim
            size, p = _varint(buf, p, end)
            q = p + size
            if q > end:
                raise _Bad("dim")
            dim = 0
            while p < q:
                k, p = _varint(buf, p, q)
                if k == 0x08:
                    dim, p = _varint(buf, p, q)
                else:
                    p = _skip(buf, p, q, k & 7)
            if dim >= _TOP_BIT:
                return None
            count *= dim
        elif key == 0x18:  # unknown_rank
            v, p = _varint(buf, p, end)
            if v:
                return None
        else:
            p = _skip(buf, p, end, key & 7)
    return count


# ------------------------------------------------------------------- reading files


def _read(path, offset, parse):
    """Feed file ``path`` from ``offset`` on to ``parse(buf, out) -> bytes used``, a chunk
    at a time; what a chunk ends with unused goes before the next one."""
    out = []
    with open(path, "rb") as f:
        if offset:
            f.seek(offset)
        pending = b""
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            buf = pending + chunk if pending else chunk
            used = parse(buf, out)
            offset += used
            pending = buf[used:]
    return out, offset


def read_tb(path, offset=0, plugins=None) -> Tuple[List[Record], int]:
    """The scalars of TensorBoard event file ``path`` from byte ``offset`` on, as
    ``(records, new_offset)``; ``new_offset`` is just past the last complete record.

    ``plugins`` (tag -> plugin name) carries what a file said about its tags from one call
    to the next: TensorFlow 2 names a tag's plugin with its first value only. Pass the
    same dict to each call on a file, or None to start empty. Raises OSError if the file
    can't be read."""
    names = {}
    if plugins is None:
        plugins = {}
    return _read(path, offset, lambda buf, out: _parse_tb(buf, out, plugins, names))


def read_jsonl(path, offset=0) -> Tuple[List[Record], int]:
    """The values in a ``.jsonl`` file of ``gpuq.metrics.log()`` from byte ``offset`` on,
    as ``(records, new_offset)``. Only complete lines are read; malformed lines and null
    values are skipped. Raises OSError if the file can't be read."""
    return _read(path, offset, _parse_jsonl)


def _parse_jsonl(buf, out) -> int:
    p = 0
    while True:
        q = buf.find(b"\n", p)
        if q < 0:
            return p
        line = buf[p:q]
        p = q + 1
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(rec, dict):
            _jsonl_record(rec, out)


def _jsonl_record(rec, out):
    step, values, ts = rec.get("step"), rec.get("values"), rec.get("ts")
    if isinstance(step, float) and step.is_integer():
        step = int(step)
    if not isinstance(step, int) or isinstance(step, bool) or not isinstance(values, dict):
        return
    wall = 0.0  # (lines of log() always have one)
    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        try:
            wall = float(ts)
        except OverflowError:
            pass
        if not math.isfinite(wall):
            wall = 0.0
    for name, v in values.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                out.append((name, step, wall, float(v)))
            except OverflowError:
                pass


# ------------------------------------------------------------------- a job's files


def job_sources(job_id, start_ts=None, end_ts=None) -> List[Source]:
    """The files job ``job_id``'s curves are in, as ``Source``s:

    * the event files named in its sources file (``"tb"`` lines), whether they exist yet
      or not;
    * the event files in its ``--tb`` folders (``"tbdir"`` lines) and their subfolders
      that were created from ``TBDIR_SLACK_S`` before ``start_ts`` to ``end_ts`` (the
      job's start and end times; None for an unfinished job). Creation time: the epoch
      in the file name (``events.out.tfevents.<epoch>.<host>...``), else its mtime. None
      before the job has started;
    * its ``.jsonl`` files (from ``gpuq.metrics.log()``).

    Paths are made real (symlinks resolved), and each file is listed once. Labels: see
    the module docstring.
    """
    job = int(job_id)
    paths = []
    seen = set()

    def add(path):
        key = os.path.normcase(path)
        if key not in seen:
            seen.add(key)
            paths.append(path)

    folders = []
    for rec in _source_lines(metrics.sources_path(job)):
        kind, path = rec.get("kind"), rec.get("path")
        # (A NUL: no file's name. On Windows, realpath() leaves such a path as it is since 3.12.)
        if not isinstance(path, str) or "\0" in path or not os.path.isabs(path):
            continue
        try:
            path = os.path.realpath(path)
        except (OSError, ValueError):  # e.g. a NUL in it
            continue
        if kind == "tb":
            add(path)
        elif kind == "tbdir" and path not in folders:
            folders.append(path)
    if start_ts is not None:
        for folder in folders:
            for path, created in _event_files(folder):
                if start_ts - TBDIR_SLACK_S <= created and (end_ts is None or created <= end_ts):
                    add(path)
    labels = _labels(paths)
    out = [Source("tb", p, labels[os.path.dirname(p)]) for p in paths]
    out += [Source("jsonl", p, "") for p in _jsonl_files(job)]
    return out


def add_tb(job_id, path, start_ts=None, end_ts=None) -> Tuple[int, int]:
    """Add TensorBoard logs to job ``job_id`` by hand: for a job whose writer gpuq didn't
    see (it ran before gpuq looked for writers, or it is TensorFlow's). Returns (the event
    files that count for the job, the event files there).

    A folder is added as ``gpuq run --tb`` adds one: its event files count if they were
    created from ``TBDIR_SLACK_S`` before ``start_ts`` to ``end_ts``. It is only added if
    some do, or if the job hasn't started (``start_ts`` None: they will count from its
    start). One event file is added as it is. Raises OSError if ``path`` is neither, or if
    the job's sources file can't be written."""
    path = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    if os.path.isfile(path):
        if not os.path.basename(path).startswith(EVENT_FILE_PREFIX):
            raise OSError("not a TensorBoard event file (events.out.tfevents.*): %s" % path)
        metrics.add_source(job_id, "tb", path)
        return 1, 1
    if not os.path.isdir(path):
        raise FileNotFoundError("no such folder: %s" % path)
    found = _event_files(path)
    if start_ts is None:
        counted = len(found)
    else:
        counted = sum(1 for _p, created in found
                      if start_ts - TBDIR_SLACK_S <= created and (end_ts is None or created <= end_ts))
    if counted or start_ts is None:
        metrics.add_source(job_id, "tbdir", path)
    return counted, len(found)


def _source_lines(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    out = []
    for line in data.splitlines():
        try:
            rec = json.loads(line)
        except (ValueError, RecursionError):  # malformed, or a line still being written
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _event_files(folder):
    """[(path, creation time)] of the event files in ``folder`` and its subfolders."""
    out = []
    walked = 0
    for root, subdirs, files in os.walk(folder):
        walked += 1
        if walked > MAX_TBDIR_FOLDERS:
            break
        subdirs[:] = sorted(d for d in subdirs if not d.startswith("."))
        for name in sorted(files):
            if not name.startswith(EVENT_FILE_PREFIX):
                continue
            path = os.path.join(root, name)
            epoch = name[len(EVENT_FILE_PREFIX):].split(".", 1)[0]
            if epoch.isascii() and epoch.isdigit():
                out.append((path, float(epoch)))
            else:
                try:
                    out.append((path, os.stat(path).st_mtime))
                except OSError:
                    pass
    return out


def _labels(paths):
    """{folder: label} for the folders of event files ``paths``: "" if there is just one
    folder; else each folder relative to their common parent ("" for the parent itself)."""
    folders = sorted({os.path.dirname(p) for p in paths})
    if len(folders) < 2:
        return {d: "" for d in folders}
    try:
        parent = os.path.commonpath(folders)
    except ValueError:  # on different drives (Windows)
        parent = None
    out = {}
    for d in folders:
        rel = os.path.relpath(d, parent) if parent else d
        out[d] = "" if rel == os.curdir else rel.replace(os.sep, "/")
    # A name every folder ends in tells them apart no better: runs/a/tb and runs/b/tb are a and b.
    while parent and all("/" in rel for rel in out.values()) and len({rel.rsplit("/", 1)[1] for rel in out.values()}) == 1:
        out = {d: rel.rsplit("/", 1)[0] for d, rel in out.items()}
    return out


def _jsonl_files(job):
    folder = metrics.metrics_dir()
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    prefix = "%d." % job
    found = []
    for name in names:
        if name.startswith(prefix) and name.endswith(".jsonl"):
            pid = name[len(prefix):-len(".jsonl")]
            if pid.isascii() and pid.isdigit():
                found.append((int(pid), name))
    return [os.path.join(folder, name) for _pid, name in sorted(found)]


# ---------------------------------------------------------------------- Curves

_ORDER = itemgetter(0, 2)  # points sort by step, then wall time


class Snapshot:
    """What a ``Curves`` had read at one moment. Never changes: ``refresh()`` makes a new
    one. Series are tuples of ``(step, value, wall_time)`` points sorted by step (then
    wall time; points of the same step from a writer restarted from a checkpoint are all
    kept, as in TensorBoard)."""

    __slots__ = ("_series", "_summaries", "_tags", "_sources", "last_step", "last_wall", "generation")

    def __init__(self, series=None, summaries=None, sources=(), last_wall=None, generation=0):
        self._series = series or {}
        self._summaries = summaries or {}
        self._tags = sorted(self._series)
        self._sources = sources
        # The highest step of any tag, and the latest wall time of any point (None: no points).
        self.last_step = max((s.last_step for s in self._summaries.values()), default=None)
        self.last_wall = last_wall
        self.generation = generation  # goes up by one with each change

    def tags(self) -> List[str]:
        return list(self._tags)

    def series(self, tag) -> Tuple[Point, ...]:
        return self._series.get(tag, ())

    def summary(self, tag) -> Optional[Summary]:
        return self._summaries.get(tag)

    def sources(self) -> Tuple[SourceState, ...]:
        return self._sources


class _File:
    __slots__ = ("label", "offset", "ident", "plugins", "points")

    def __init__(self, label):
        self.label = label
        self.offset = 0  # read up to here
        self.ident = None  # (st_dev, st_ino) when read
        self.plugins = {}  # for read_tb
        self.points = 0


class Curves:
    """The curves of one job, read incrementally.

    ``start_ts`` and ``end_ts`` are the job's start and end times (its DB row's; None
    while not started / not finished). The caller updates them when they change: each
    ``refresh()`` uses their values of the moment. ``refresh()`` never raises for files
    that are missing or can't be read.
    """

    def __init__(self, job_id, start_ts=None, end_ts=None):
        self.job_id = int(job_id)
        self.start_ts = start_ts
        self.end_ts = end_ts
        self._refreshing = threading.Lock()  # one refresh() at a time
        self._lock = threading.Lock()  # guards _snap
        self._files: Dict[str, _File] = {}  # path -> state; refresh() only
        self._snap = Snapshot()

    def refresh(self) -> bool:
        """Read what is new: files that appeared and what was appended to the others.
        A file that shrank, disappeared, was replaced or got another label is read again
        from the start (with everything else: the data is rebuilt). Returns whether
        anything changed (points, or the list of sources)."""
        with self._refreshing:
            return self._refresh()

    def _refresh(self):
        sources = job_sources(self.job_id, self.start_ts, self.end_ts)
        stats = {s.path: _stat(s.path) for s in sources}
        current = {s.path: s for s in sources}
        published = self._snap
        old = published
        files = self._files
        rebuilt = any(f.offset and _changed(f, current.get(path), stats.get(path)) for path, f in files.items())
        if rebuilt:
            files = {}
            old = Snapshot()
        new: Dict[str, List[Point]] = {}
        for s in sources:
            f = files.get(s.path)
            if f is None or f.label != s.label:  # (an unread file can change label freely)
                f = files[s.path] = _File(s.label)
            st = stats[s.path]
            if st is None or st.st_size <= f.offset:
                continue
            try:
                if s.kind == "tb":
                    recs, offset = read_tb(s.path, f.offset, f.plugins)
                else:
                    recs, offset = read_jsonl(s.path, f.offset)
            except OSError:
                continue
            f.offset, f.ident = offset, (st.st_dev, st.st_ino)
            f.points += len(recs)
            prefix = s.label + "/" if s.label else ""
            for tag, step, wall, value in recs:
                if prefix:
                    tag = prefix + tag
                pts = new.get(tag)
                if pts is None:
                    pts = new[tag] = []
                pts.append((step, value, wall))
        self._files = {path: files[path] for path in current}

        states = tuple(SourceState(s.kind, s.path, s.label, stats[s.path] is not None, self._files[s.path].points)
                       for s in sources)
        if not (rebuilt or new or states != published.sources()):
            return False
        series = dict(old._series)
        summaries = dict(old._summaries)
        last_wall = old.last_wall
        for tag, pts in new.items():
            pts.sort(key=_ORDER)
            prev = series.get(tag, ())
            if prev and _ORDER(pts[0]) < _ORDER(prev[-1]):  # goes back: sort it all again
                merged = tuple(sorted(prev + tuple(pts), key=_ORDER))
                summaries[tag] = _summarize(merged, merged)
            else:  # (the usual case: only later steps)
                merged = prev + tuple(pts)
                summaries[tag] = _summarize(merged, pts, summaries.get(tag) if prev else None)
            series[tag] = merged
            wall = max(p[2] for p in pts)
            last_wall = wall if last_wall is None else max(last_wall, wall)
        snap = Snapshot(series, summaries, states, last_wall, published.generation + 1)
        with self._lock:
            self._snap = snap
        return True

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snap

    def tags(self) -> List[str]:
        """All tags, sorted."""
        return self.snapshot().tags()

    def series(self, tag) -> Tuple[Point, ...]:
        """The points of ``tag``: ``(step, value, wall_time)``, sorted by step (then wall
        time). Empty for an unknown tag."""
        return self.snapshot().series(tag)

    def summary(self, tag) -> Optional[Summary]:
        return self.snapshot().summary(tag)

    def sources(self) -> Tuple[SourceState, ...]:
        """The job's files at the last refresh(), with whether each exists and how many
        points were read from it."""
        return self.snapshot().sources()

    @property
    def last_step(self) -> Optional[int]:
        return self.snapshot().last_step

    @property
    def last_wall(self) -> Optional[float]:
        return self.snapshot().last_wall

    @property
    def generation(self) -> int:
        """Goes up by one each time refresh() changes something."""
        return self.snapshot().generation


def _stat(path):
    try:
        return os.stat(path)
    except (OSError, ValueError):
        return None


def _changed(f, source, st):
    """Whether file state ``f`` no longer holds for the file: not a source any more, not
    there, shorter than what was read, replaced, or with another label."""
    return (source is None or st is None or st.st_size < f.offset or source.label != f.label
            or (st.st_dev, st.st_ino) != f.ident)


def _summarize(points, added, base=None):
    """Summary of ``points``, of which ``added`` are new to ``base`` (the summary of the
    others), or all of them with no ``base``."""
    lo, hi = (base.min, base.max) if base is not None else (None, None)
    for _step, v, _wall in added:
        if math.isfinite(v):
            if lo is None or v < lo:
                lo = v
            if hi is None or v > hi:
                hi = v
    return Summary(len(points), points[0][0], points[-1][0], points[-1][1], lo, hi)


# --------------------------------------------------------------------- helpers


def downsample(points: Sequence, max_points: int) -> list:
    """At most ``max_points`` of ``points``, evenly spread, always with the first and the
    last. Fewer points than that: all of them."""
    n = len(points)
    if n <= max_points:
        return list(points)
    if max_points <= 0:
        return []
    if max_points == 1:
        return [points[-1]]
    last, m = n - 1, max_points - 1
    return [points[(i * last + m // 2) // m] for i in range(max_points)]  # i * last / m, rounded


# TensorBoard's smoothing slider stops here; a weight of 1 would flatten a curve to 0.
MAX_SMOOTHING = 0.999


def smooth(values: Sequence[float], weight: float) -> List[float]:
    """TensorBoard's smoothing of a series' values: an exponential moving average with
    ``weight`` (0 to ``MAX_SMOOTHING``; 0 leaves the values as they are), debiased so the
    start isn't pulled towards 0. Non-finite values are passed through and left out of
    the average; a constant series is left as it is."""
    # TensorBoard's scalar dashboard: resmoothDataset() in
    # tensorboard/components/vz_line_chart2/line-chart.ts, and the same in the newer scalar
    # card of its Angular web app (classicSmoothing()); both checked against the code in
    # tensorboard 2.21's webfiles.zip. Per point: if all values are equal, unchanged; else
    # for a finite v: last = last * w + (1 - w) * v; n += 1; shown: last / (1 - w ** n);
    # a non-finite v is shown as it is and changes neither last nor n.
    values = list(values)
    if not weight > 0:  # (also nan)
        return values
    weight = min(weight, MAX_SMOOTHING)
    if values and all(v == values[0] for v in values):
        return values
    out = []
    last = 0.0
    n = 0
    for v in values:
        if math.isfinite(v):
            last = last * weight + (1 - weight) * v
            n += 1
            out.append(last / (1 - weight ** n))
        else:
            out.append(v)
    return out
