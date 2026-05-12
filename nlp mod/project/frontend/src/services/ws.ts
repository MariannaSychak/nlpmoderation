export type WSMessage =
  | { type: "history"; payload: { messages: any[] } }
  | { type: "message"; payload: any }
  | { type: "error"; payload: { message: string } }
  | { type: "pong"; payload: {} };

export function connectWs(onMessage: (m: WSMessage) => void) {
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
  const ws = new WebSocket(url);
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      onMessage(msg);
    } catch {}
  };
  return ws;
}

