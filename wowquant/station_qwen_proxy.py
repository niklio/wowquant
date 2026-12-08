"""Private resident transport for the station Qwen release."""

import socket

from .resident_vlm import ResidentProxyError, ResidentVLMProxyBackend, create_backend as create_resident_proxy


class StationRequestSocket:
    def __init__(self, connection: socket.socket) -> None:
        self.connection = connection
        # An ordinary station JPEG should fit in the socket buffer even if the
        # resident worker is briefly busy warming or classifying perception.
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)

    def sendall(self, packet: bytes) -> None:
        try:
            self.connection.sendall(packet)
        except TimeoutError as error:
            # The peer may already have a prefix of this JSONL request.
            self.connection.close()
            raise ResidentProxyError(
                "resident_proxy_send_timeout", "Timed out sending a complete station decision request."
            ) from error

    def settimeout(self, timeout: float | None) -> None:
        if self.connection.fileno() >= 0:
            self.connection.settimeout(timeout)
        elif timeout is not None:
            raise ResidentProxyError("resident_proxy_closed", "The station decision connection is closed.")

    def recv(self, size: int) -> bytes:
        return self.connection.recv(size)

    def close(self) -> None:
        self.connection.close()


def create_backend(model_path: str) -> ResidentVLMProxyBackend:
    proxy = create_resident_proxy(model_path)
    try:
        proxy._socket = StationRequestSocket(proxy._socket)
    except OSError:
        proxy.close()
        raise
    return proxy
