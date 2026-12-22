import { useEffect, useRef, useState } from 'react';
import { getWsUrl } from '../services/api';

/**
 * Managed WebSocket hook supporting JSON messages, binary JPEG frames
 * (`4-byte big-endian frameId + JPEG`), ping/pong heartbeat, and exponential backoff.
 */
export function useWebSocket(channelPath, onMessage, enabled = true, { binary = false } = {}) {
  const [connected, setConnected] = useState(false);
  const [lastMessageAt, setLastMessageAt] = useState(null);
  const wsRef = useRef(null);
  const handlerRef = useRef(onMessage);

  useEffect(() => {
    handlerRef.current = onMessage;
  }, [onMessage]);

  useEffect(() => {
    if (!enabled) {
      setConnected(false);
      return undefined;
    }

    let cancelled = false;
    let reconnectTimer = null;
    let heartbeatTimer = null;
    let attempt = 0;

    function clearTimers() {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }
    }

    function connect() {
      if (cancelled) return;
      try {
        const ws = new WebSocket(getWsUrl(channelPath));
        if (binary) {
          ws.binaryType = 'arraybuffer';
        }
        wsRef.current = ws;

        ws.onopen = () => {
          if (cancelled) return;
          attempt = 0;
          setConnected(true);
          heartbeatTimer = setInterval(() => {
            if (ws.readyState === WebSocket.OPEN) {
              try {
                ws.send('ping');
              } catch {
                // ignore
              }
            }
          }, 15000);
        };

        ws.onmessage = (evt) => {
          setLastMessageAt(Date.now());
          if (evt.data instanceof ArrayBuffer) {
            const buf = evt.data;
            if (buf.byteLength <= 4) return;
            const frameId = new DataView(buf, 0, 4).getUint32(0, false);
            const jpegBlob = new Blob([buf.slice(4)], { type: 'image/jpeg' });
            const objectUrl = URL.createObjectURL(jpegBlob);
            handlerRef.current?.({
              type: 'binary_frame',
              frameId,
              objectUrl,
              byteLength: buf.byteLength - 4,
            });
            return;
          }

          if (evt.data === 'pong') return;
          try {
            const parsed = JSON.parse(evt.data);
            if (parsed?.type === 'heartbeat') return;
            handlerRef.current?.(parsed);
          } catch {
            // ignore malformed text payloads
          }
        };

        ws.onclose = () => {
          clearTimers();
          if (!cancelled) {
            setConnected(false);
            const delayMs = Math.min(8000, 1000 * Math.pow(2, attempt));
            attempt = Math.min(attempt + 1, 4);
            reconnectTimer = setTimeout(connect, delayMs);
          }
        };

        ws.onerror = () => {
          try {
            ws.close();
          } catch {
            // ignore
          }
        };
      } catch {
        if (!cancelled) {
          const delayMs = Math.min(8000, 1000 * Math.pow(2, attempt));
          attempt = Math.min(attempt + 1, 4);
          reconnectTimer = setTimeout(connect, delayMs);
        }
      }
    }

    connect();

    return () => {
      cancelled = true;
      clearTimers();
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
    };
  }, [channelPath, enabled, binary]);

  return { connected, lastMessageAt };
}
