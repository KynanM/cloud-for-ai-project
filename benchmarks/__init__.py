"""The software metric: workloads, measurements, software experiments, error behaviour and
containers.
"""

import warnings

# On every import of its TestClient, Starlette reports that it prefers httpx2 to httpx. That only
# changes with other versions, and those are fixed in requirements-dev.lock.
warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient` is deprecated")
