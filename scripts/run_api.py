"""Start the HoopVision FastAPI server with uvicorn."""

from __future__ import annotations

import argparse


def main() -> None:
    """Parse host/port and run uvicorn."""
    parser = argparse.ArgumentParser(description="Run the HoopVision HTTP API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("hoop_vision.api.app:app", host=args.host, port=args.port, factory=False)


if __name__ == "__main__":
    main()
