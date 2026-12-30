import copy

import numpy as np
import pytest

from cloudvolume import CloudVolume
import igneous.task_creation as tc
from igneous.task_creation.image import create_sharded_image_info
from igneous.tasks import ImageShardTransferTask

CHUNK = (64, 64, 64)

def make_source(path, shape=(256, 256, 128)):
  rng = np.random.default_rng(0)
  img = rng.integers(1, 255, size=shape, dtype=np.uint8)
  CloudVolume.from_numpy(
    img, vol_path=path, resolution=(4, 4, 40),
    chunk_size=CHUNK, layer_type="image", progress=False,
  )
  return img

def shifted(img, shift, shape):
  """Place img at shift inside an empty volume, dropping what doesn't fit."""
  out = np.zeros(shape, dtype=img.dtype)
  shift = np.array(shift)
  lo = np.maximum(shift, 0)
  hi = np.minimum(shift + img.shape, shape)
  if np.all(hi > lo):
    dst = tuple(slice(a, b) for a, b in zip(lo, hi))
    src = tuple(slice(a, b) for a, b in zip(lo - shift, hi - shift))
    out[dst] = img[src]
  return out

@pytest.mark.parametrize("memory_target", [ 500000, int(3.5e9) ]) # many shards, one shard
@pytest.mark.parametrize("move_dest", [ False, True ])
@pytest.mark.parametrize("translate", [ (64,64,64), (-64,0,0), (100,20,10), (640,0,0) ])
def test_shard_transfer_translate(tmp_path, translate, move_dest, memory_target):
  src = f"file://{tmp_path}/src"
  dest = f"file://{tmp_path}/dest"
  img = make_source(src)

  tasks = tc.create_image_shard_transfer_tasks(
    src, dest, chunk_size=CHUNK, translate=translate,
    dest_voxel_offset=(translate if move_dest else None),
    memory_target=memory_target,
  )
  for task in tasks:
    task()

  cv = CloudVolume(dest, progress=False)
  shift = (0,0,0) if move_dest else translate
  assert tuple(cv.voxel_offset) == (translate if move_dest else (0,0,0))
  assert np.array_equal(cv[:][...,0], shifted(img, shift, img.shape))

@pytest.mark.parametrize("offset", [ (0,0,0), (-64,0,0) ])
@pytest.mark.parametrize("translate", [ (0,0,0), (64,0,0) ])
def test_shard_transfer_into_larger_volume(tmp_path, translate, offset):
  src = f"file://{tmp_path}/src"
  dest = f"file://{tmp_path}/dest"
  img = make_source(src)

  size = (512, 256, 128)
  info = copy.deepcopy(CloudVolume(src).info)
  scale = info["scales"][0]
  scale["size"] = list(size)
  scale["voxel_offset"] = list(offset)
  scale["sharding"] = create_sharded_image_info(
    dataset_size=size, chunk_size=CHUNK, encoding="raw", dtype="uint8",
  )
  CloudVolume(dest, info=info).commit_info()

  ImageShardTransferTask(src, dest, shape=size, offset=offset, translate=translate)

  cv = CloudVolume(dest, progress=False)
  shift = np.array(translate) - np.array(offset)
  assert np.array_equal(cv[:][...,0], shifted(img, shift, size))
