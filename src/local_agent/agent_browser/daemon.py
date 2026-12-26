"""Unix socket server + client for OpenAI-compatible API.

The server runs a FastAPI app and exposes it over a Unix domain socket.
The client provides a simple sync/async interface for local use.
"""

import asyncio
import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

class DaemonServer:
    """Unix socket server exposing OpenAI-compatible endpoints."""

    def __init__(self, socket_path: Path):
        self.socket_path = socket_path
        self.app = FastAPI()
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        self.running = False
        self.uvicorn_thread: Optional[threading.Thread] = None

    def add_handler(self, path: str, handler: Callable[[dict], dict]):
        """Add a JSON-RPC style handler for a given path."""
        @self.app.post(f"/{path}")
        async def rpc_handler(request: dict):
            try:
                result = handler(request)
                return JSONResponse(result)
            except Exception as e:
                return JSONResponse({"error": str(e)}, status=500)

    def start(self):
        """Start the Uvicorn server in a background thread."""
        if self.running:
            return
        self.running = True
        # Run Uvicorn with Unix socket transport
        def run():
            uvicorn.run(
                self.app,
                uds=self.socket_path,
                uds_permission_mode="755",
                transport="unix",
                log_level="error",
            )
        self.uvicorn_thread = threading.Thread(target=run, daemon=True)
        self.uvicorn_thread.start()
        # Wait a moment for server to start
        time.sleep(0.5)

    def stop(self):
        """Stop the server and clean up the socket file."""
        self.running = False
        if self.uvicorn_thread:
            self.uvicorn_thread.join(timeout=1.0)
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def call(self, endpoint: str, payload: dict) -> dict:
        """Synchronous Unix socket client call."""
        if not self.running:
            raise RuntimeError("Daemon not running")
        # Unix socket client
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(str(self.socket_path))
            # Send JSON length-prefixed message
            msg = json.dumps(payload).encode('utf-8')
            sock.sendall(struct.pack('>I', len(msg)))
            sock.sendall(msg)
            # Read response length
            hdr = sock.recv(4)
            if not hdr:
                raise ConnectionError("No response header")
            resp_len = struct.unpack('>I', hdr)[0]
            resp_data = sock.recv(resp_len)
            return json.loads(resp_data.decode('utf-8'))
        finally:
            sock.close()

    async def acall(self, endpoint: str, payload: dict) -> dict:
        """Async Unix socket client call."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.call, endpoint, payload)
