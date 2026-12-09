"""Write the small TensorBoard fixture in tests/data/tb/ with the real libraries.

The suite does not run this: it reads the files it wrote, which are committed. To write
them again (after changing what is written here: change what the tests expect to match,
``TORCH_TAGS`` and ``KERAS_TAGS`` in tests/test_curves.py), from the checkout::

    CUDA_VISIBLE_DEVICES= /path/to/venv/bin/python tests/data/make_tb_fixture.py

with torch 2.x, tensorboard 2.x and numpy in that venv (written with torch 2.15 and
tensorboard 2.21). CPU only: nothing here uses CUDA. The clock is fixed while writing and
the files are renamed afterwards (no host name, pid or date of the run in their names),
so running it again writes the same bytes.

What it writes:

* ``tb/torch/``: ``torch.utils.tensorboard.SummaryWriter``, as PyTorch, Lightning and
  Stable-Baselines3 log: ``add_scalar`` in its three encodings (``simple_value``,
  ``new_style=True``: a float32 tensor, and with ``double_precision=True``: a float64
  tensor), ``add_scalars`` (one subfolder per key, ``acc_train/`` and ``acc_val/``),
  ``add_histogram``, ``add_text`` and ``add_hparams`` (a subfolder ``hp/`` holding the
  hparams plugin's summaries and the metric as a scalar).
* ``tb/keras/``: what TensorFlow 2 / Keras's TensorBoard callback writes, made with
  tensorboard's own ``EventFileWriter`` and protos: ``train/`` and ``validation/``
  folders, one value per event, scalars as one-element tensors whose metadata (plugin
  "scalars") comes with the first value of each tag only; plus the Keras model (a string
  tensor) and a histogram, which are not scalars.
"""

import os
import shutil
import sys
import tempfile
import time

EPOCH = 1765300000  # the epoch in the files' names, and their clock

# tb/torch: (step, value) by tag. Wall time: EPOCH + step.
TORCH_OLD = {"loss/old": [(1, 2.5), (2, 1.25), (262144, 0.1)]}  # add_scalar(): simple_value (float32)
TORCH_NEW = {"loss/new": [(1, 0.75), (2, 0.3)]}  # add_scalar(new_style=True): a float32 tensor
TORCH_DOUBLE = {"lr": [(1, 0.1), (2, 3e-4)]}  # ... and double_precision=True: a float64 tensor
TORCH_SCALARS = [(1, {"train": 0.5, "val": 0.4}), (2, {"train": 0.75, "val": 0.6})]  # add_scalars("acc", ...)
TORCH_HPARAMS = ({"lr": 0.1, "batch": 64}, {"score": 0.875})  # add_hparams(), at step 2, wall time EPOCH

# tb/keras: (tag, step, value) in the order written; train's tensors hold their value in
# tensor_content, validation's in float_val (TensorFlow writes either). Wall time: EPOCH + 10 * epoch + 1.
KERAS = {
    "train": [(tag, epoch, v) for epoch, vals in enumerate([(0.9, 0.5, 0.001), (0.6, 0.7, 0.001), (0.45, 0.8, 0.0005)])
              for tag, v in zip(("epoch_loss", "epoch_accuracy", "epoch_learning_rate"), vals)],
    "validation": [(tag, step, v) for epoch, (loss, acc) in enumerate([(1.0, 0.45), (0.7, 0.65), (0.55, 0.75)])
                   for tag, step, v in (("epoch_loss", epoch, loss), ("epoch_accuracy", epoch, acc),
                                        ("evaluation_loss_vs_iterations", 100 * (epoch + 1), loss))],
}


def write_torch(logdir):
    import numpy as np
    from torch.utils.tensorboard import SummaryWriter

    w = SummaryWriter(logdir)
    for tag, points in TORCH_OLD.items():
        for step, v in points:
            w.add_scalar(tag, v, step, walltime=EPOCH + step)
    for tag, points in TORCH_NEW.items():
        for step, v in points:
            w.add_scalar(tag, v, step, walltime=EPOCH + step, new_style=True)
    for tag, points in TORCH_DOUBLE.items():
        for step, v in points:
            w.add_scalar(tag, v, step, walltime=EPOCH + step, new_style=True, double_precision=True)
    for step, vals in TORCH_SCALARS:
        w.add_scalars("acc", vals, step, walltime=EPOCH + step)
    w.add_histogram("weights", np.array([0.0, 1.0, 1.0, 2.0]), 1, bins=3, walltime=EPOCH + 1)
    w.add_text("note", "hello", 1, walltime=EPOCH + 1)
    w.add_hparams(*TORCH_HPARAMS, run_name="hp", global_step=2)
    w.close()


def write_keras(logdir):
    import struct

    from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2, tensor_shape_pb2
    from tensorboard.plugins.graph import metadata as graph_meta
    from tensorboard.plugins.histogram import metadata as histogram_meta
    from tensorboard.plugins.scalar import metadata as scalar_meta
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    def value(tag, tensor, meta, described):
        v = summary_pb2.Summary.Value(tag=tag, tensor=tensor)
        if tag not in described:  # the metadata with a tag's first value only
            described.add(tag)
            v.metadata.CopyFrom(meta)
        return v

    def shape(*dims):
        return tensor_shape_pb2.TensorShapeProto(dim=[tensor_shape_pb2.TensorShapeProto.Dim(size=d) for d in dims])

    scalars = scalar_meta.create_summary_metadata(display_name="", description="")
    for run, points in KERAS.items():
        w = EventFileWriter(os.path.join(logdir, run), filename_suffix=".v2")
        described = set()

        def write(step, wall, v):
            w.add_event(event_pb2.Event(wall_time=wall, step=step, summary=summary_pb2.Summary(value=[v])))

        if run == "train":  # the model, as Keras writes it at the start: not a scalar
            model = tensor_pb2.TensorProto(dtype="DT_STRING", tensor_shape=shape(),
                                           string_val=[b'{"class_name": "Sequential", "config": {}}'])
            meta = summary_pb2.SummaryMetadata(
                plugin_data=summary_pb2.SummaryMetadata.PluginData(plugin_name=graph_meta.PLUGIN_NAME_KERAS_MODEL))
            write(0, EPOCH, value("keras", model, meta, described))
        for tag, step, v in points:
            epoch = step if step < 100 else step // 100 - 1
            if run == "train":
                t = tensor_pb2.TensorProto(dtype="DT_FLOAT", tensor_shape=shape(), tensor_content=struct.pack("<f", v))
            else:
                t = tensor_pb2.TensorProto(dtype="DT_FLOAT", tensor_shape=shape(), float_val=[v])
            write(step, EPOCH + 10 * epoch + 1, value(tag, t, scalars, described))
            if run == "train" and tag == "epoch_loss" and epoch < 2:  # a histogram (k buckets of left, right, count)
                h = tensor_pb2.TensorProto(dtype="DT_DOUBLE", tensor_shape=shape(2, 3),
                                           tensor_content=struct.pack("<6d", -1.0, 0.0, 3.0, 0.0, 1.0, 5.0 + epoch))
                write(epoch, EPOCH + 10 * epoch + 2, value("dense/kernel/histogram", h,
                                                           histogram_meta.create_summary_metadata("", ""), described))
        w.close()


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tb")
    real_time = time.time
    time.time = lambda: float(EPOCH)  # the event files' names and first records, hparams' wall times
    tmp = tempfile.mkdtemp(prefix="tb-fixture-")
    try:
        write_torch(os.path.join(tmp, "torch"))
        write_keras(os.path.join(tmp, "keras"))
        time.time = real_time
        shutil.rmtree(out, ignore_errors=True)
        for root, _dirs, files in sorted(os.walk(tmp)):
            events = [f for f in files if f.startswith("events.out.tfevents.")]
            if not events:
                continue
            assert len(events) == 1, (root, events)
            suffix = ".v2" if events[0].endswith(".v2") else ""
            dest = os.path.join(out, os.path.relpath(root, tmp))
            os.makedirs(dest, exist_ok=True)
            name = os.path.join(dest, "events.out.tfevents.%d.fixture.1.0%s" % (EPOCH, suffix))
            shutil.copyfile(os.path.join(root, events[0]), name)
            print("%5d  %s" % (os.path.getsize(name), os.path.relpath(name, out)))
    finally:
        time.time = real_time
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
