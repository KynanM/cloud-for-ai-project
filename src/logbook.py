"""Set up logging, once per command: to the console and to a file in the log folder.

Every module creates its own logger with `logging.getLogger(__name__)`. Only the commands
(`python -m src.train`, `src.predict`, `src.evaluate`, the API) call `set_up_logging()`. A module
that is used as a library, for example in the tests, does not touch the logging.

Two formats (`log_format` in the config, or the environment variable OVERBOOKING_LOG_FORMAT):

- text: one readable line per event (the default on the command line)
- json: one JSON object per line, with time, level, module, text and the fields the code passes
  (`logger.info("request", extra={"fields": {...}})`). This way src.serving.monitoring can read the
  logs without parsing text

The log file rotates every night and is kept for 30 days (`log_retention_days`).
"""

import json
import logging
import logging.handlers
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        """One log line as one JSON object, with the extra fields of the caller."""
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "module": record.name,
            "text": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def set_up_logging(cfg: dict, command: str) -> Path:
    """Level INFO, to stdout and to `<logs>/<command>.log`. Returns the path of the log file.

    The log folder is set in `configs/default.yaml` (`logs`). `force=True` replaces the existing
    handlers, so two commands in the same process do not log twice.
    """
    # Windows console (cp1252): characters such as ≤ and € must not make a log line fail
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log_dir = Path(cfg["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    file = log_dir / f"{command}.log"
    log_format = os.environ.get("OVERBOOKING_LOG_FORMAT", cfg.get("log_format", "text"))
    formatting = JsonFormatter() if log_format == "json" else logging.Formatter(LOG_FORMAT)
    to_file = logging.handlers.TimedRotatingFileHandler(
        file, when="midnight", backupCount=cfg.get("log_retention_days", 30), encoding="utf-8"
    )
    handlers = [logging.StreamHandler(sys.stdout), to_file]
    for h in handlers:
        h.setFormatter(formatting)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    return file
