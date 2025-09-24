from typing import Optional

import smallpond


def init(
  num_executors: Optional[int] = None,
  data_root: Optional[str] = None,
  platform: Optional[str] = None,
  bind_numa_node: Optional[bool] = None,
  **kwargs,
):
  """Initialize a smallpond Session for stillwater pipelines."""
  return smallpond.init(
    num_executors=num_executors,
    data_root=data_root,
    platform=platform,
    bind_numa_node=bind_numa_node,
    **kwargs,
  )
