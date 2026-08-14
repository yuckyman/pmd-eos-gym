# herdr FPS: the 500ms ack-wait (and how it was found)

How pmd_watch went from ~2fps to 60+ fps in herdr — the investigation, the
root cause, the fix, and the measured numbers. Applies to any pane.graphics.stream
client (pmd_watch, src/rl/render.py, future Pi deploy).

## The symptom

herdr video was reported as "capped at ~4-5fps server-side regardless of size or
format". A first benchmark confirmed it: 30 frames in 15.3s = **1.96fps**, and PNG
vs raw-RGB frames were *identical* (1.96 vs 1.97) — so it was NOT the client's
encode cost.

## The tell

30 frames / 15.3s = **510ms per frame**. The per-frame call was
`stream_send_frame(..., wait_ms=500)` — and every frame took almost exactly the
500ms read-timeout. That is the classic signature of *waiting on an ack that
never arrives*.

## The root cause

herdr's stream protocol **acks with silence**: it writes an error line only when
a frame is *rejected* (then the stream closes); accepted frames get no reply.
`stream_send_frame` set a 500ms socket read-timeout to catch error lines, then
blocked the full 500ms on every single frame waiting for a line that never comes.
The server was never the bottleneck — the client was sleeping 500ms per frame.

## The fix

Keep a *tiny* read-timeout just to catch rejection lines without blocking:

| wait_ms | fps (raw rgb, NEAREST) |
|--------:|------------------------:|
| 500     | 1.98                    |
| 10      | 72.6                    |
| 2       | 212.9 (client-side)     |

- `dev/herdr_graphics.py`: `stream_send_frame` default `wait_ms` **200 → 10**
  (the default is what every caller — incl. src/rl/render.py — uses).
- `dev/pmd_watch.py`: passes `wait_ms=10`, defaults to raw **rgb** frames (no PNG
  encode) and **NEAREST** resize: LANCZOS 61.9fps vs NEAREST 73.2fps.

## What the real ceilings are

- herdr stream path (client side): **62-73fps**; the remaining cap is the host
  terminal's repaint (refresh-bound, ~60fps).
- Emulator-driven pmd_watch (renders once per 16-frame turn while the game runs
  at ~4x realtime): **~15fps fullscreen** (117 frames / 8s) — this is the
  emulator's render cadence, not the protocol.
- ghostty (raw kitty escapes): client PNG-encode at 4x scale = 149fps, 6x = 72fps
  (30fps ghostty is realistic); flicker is avoided by draw-then-delete (transmit
  the new frame, then delete the previous id).

## Method note (how to find these)

1. Measure first: `n frames / wall time`. 510ms/frame for a 500ms timeout is the
   tell — a server cap would vary with size/format; a constant ~timeout per frame
   means you're *waiting*.
2. Compare formats at the same size (png vs rgb identical => not encode).
3. Vary the one knob you suspect (wait_ms) and re-measure — 2fps -> 73fps in one
   change proves the bottleneck was the wait.

## Other traps hit along the way

- **SIGTERM through a ctypes callback is swallowed.** Raising KeyboardInterrupt
  from a signal handler while the libretro core is inside `video_refresh` yields
  "Exception ignored on calling ctypes callback function" and the exception never
  reaches your loop. Fix: the handler sets a flag; the drive loop checks it once
  back in Python and raises there (clean shutdown + fps report on pkill).
- **Stale stream sockets.** `kill -9` of a streamer leaves herdr believing the
  pane has an active stream (`stream_conflict` on the next open). Always kill the
  old process (and its pane shell) before relaunching; the pane's `clear` helps.
- **The pane's terminal is separate from the image layer.** pmd_watch draws its
  text panel to its own stdout — for the two-column layout it must run *inside*
  the pane it streams to (`herdr pane run <pane> 'python3 dev/pmd_watch.py ...'`),
  so the text lives in the pane's terminal and the image layer overlays the right.
