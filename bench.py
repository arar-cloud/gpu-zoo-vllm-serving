"""Isolated benchmark entrypoint for Swayashin GPU Efficiency serving validation."""

import json
from src.serve_wrapper import serve_batch


if __name__ == "__main__":
    result = serve_batch([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    print(json.dumps({"outputs": result}))
