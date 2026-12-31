"""Local SMTP Test Sink Server for WasteScope Municipal Notification Testing.

Strict Compliance Rule:
"Tests may use only (a) the team's own mailbox that I name in chat, or
(b) a local SMTP sink container clearly labelled 'local test sink, not a recipient'.
Neither counts as municipal delivery."
"""
import email
import socket
import threading
import time
import uuid
from typing import List, Dict, Any, Optional

SINK_BANNER = "220 127.0.0.1 WasteScope Local Test Sink (local test sink, not a recipient) ESMTP\r\n"
SINK_LABEL = "local test sink, not a recipient"


class ReceivedMessage:
    def __init__(self, mail_from: str, rcpt_to: List[str], data: str):
        self.id = str(uuid.uuid4())
        self.timestamp = time.time()
        self.mail_from = mail_from
        self.rcpt_to = rcpt_to
        self.raw_data = data
        self.headers: Dict[str, str] = {}
        self.body: str = ""
        self._parse_raw()

    def _parse_raw(self):
        try:
            parsed = email.message_from_string(self.raw_data, policy=email.policy.default)
            for k, v in parsed.items():
                self.headers[k.lower()] = str(v)
            body_part = parsed.get_body(preferencelist=('plain', 'html'))
            if body_part:
                self.body = body_part.get_content()
            else:
                self.body = parsed.get_content()
        except Exception:
            parts = self.raw_data.split("\r\n\r\n", 1)
            b = parts[1] if len(parts) == 2 else self.raw_data
            import base64
            try:
                self.body = base64.b64decode(b.replace("\r\n", "").strip(". ")).decode("utf-8", errors="replace")
            except Exception:
                self.body = b



class LocalTestSinkServer:
    """A real TCP-based SMTP server for testing transmission without external delivery."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self.port = port
        self.server_socket: Optional[socket.socket] = None
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        self.received_messages: List[ReceivedMessage] = []
        self.label = SINK_LABEL

    def start(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        # If port was 0, get the allocated ephemeral port
        self.port = self.server_socket.getsockname()[1]
        self.server_socket.listen(5)
        self.is_running = True
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def clear(self):
        self.received_messages.clear()

    def _accept_loop(self):
        self.server_socket.settimeout(0.5)
        while self.is_running:
            try:
                conn, _ = self.server_socket.accept()
                client_thread = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                client_thread.start()
            except socket.timeout:
                continue
            except Exception:
                if not self.is_running:
                    break

    def _handle_client(self, conn: socket.socket):
        conn.settimeout(10.0)
        try:
            conn.sendall(SINK_BANNER.encode("utf-8"))
            mail_from = ""
            rcpt_to: List[str] = []
            in_data = False
            data_buffer = []

            while self.is_running:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")

                if in_data:
                    data_buffer.append(text)
                    combined = "".join(data_buffer)
                    if "\r\n.\r\n" in combined or "\n.\n" in combined or combined.endswith("\r\n."):
                        in_data = False
                        msg_id = f"SINK-{int(time.time())}-{uuid.uuid4().hex[:6]}"
                        msg = ReceivedMessage(mail_from=mail_from, rcpt_to=rcpt_to, data=combined)
                        self.received_messages.append(msg)
                        conn.sendall(f"250 2.0.0 OK: message accepted by [{SINK_LABEL}] id={msg_id}\r\n".encode("utf-8"))
                        mail_from = ""
                        rcpt_to = []
                        data_buffer = []
                    continue

                lines = text.split("\r\n")
                for line in lines:
                    if not line:
                        continue
                    upper = line.upper()
                    if upper.startswith("HELO") or upper.startswith("EHLO"):
                        conn.sendall(f"250-127.0.0.1 ({SINK_LABEL})\r\n250 HELP\r\n".encode("utf-8"))
                    elif upper.startswith("MAIL FROM:"):
                        mail_from = line[10:].strip("<> ")
                        conn.sendall(b"250 2.1.0 Sender OK\r\n")
                    elif upper.startswith("RCPT TO:"):
                        rec = line[8:].strip("<> ")
                        rcpt_to.append(rec)
                        conn.sendall(b"250 2.1.5 Recipient OK\r\n")
                    elif upper == "DATA":
                        in_data = True
                        data_buffer = []
                        conn.sendall(b"354 Start mail input; end with <CRLF>.<CRLF>\r\n")
                    elif upper.startswith("RSET"):
                        mail_from = ""
                        rcpt_to = []
                        in_data = False
                        data_buffer = []
                        conn.sendall(b"250 2.0.0 Reset state OK\r\n")
                    elif upper.startswith("NOOP"):
                        conn.sendall(b"250 2.0.0 OK\r\n")
                    elif upper.startswith("QUIT"):
                        conn.sendall(f"221 2.0.0 Service closing transmission channel ({SINK_LABEL})\r\n".encode("utf-8"))
                        return
                    else:
                        conn.sendall(b"502 5.5.2 Command not implemented\r\n")
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
