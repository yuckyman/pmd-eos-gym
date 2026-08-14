"""One-shot kitty graphics proof: transmit a bright quadrant image and leave it.

If you can see half red / half blue (with a green band), kitty rendering works
through herdr -> Ghostty. Run interactively in a herdr pane.
"""
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../dev")
from kitty import supports_kitty, transmit_png, hide_cursor
from PIL import Image
import numpy as np

w, h = 320, 200
img = np.zeros((h, w, 3), dtype=np.uint8)
HL = w // 2
HB = h // 3
img[:HB, :HL] = (255, 0, 0)    # top-left red
img[:HB, HL:] = (0, 0, 255)    # top-right blue
img[HB:HB+20, :] = (0, 255, 0)  # green band
img[HB+20:, :HL] = (255, 255, 0)  # bottom-left yellow
img[HB+20:, HL:] = (255, 0, 255)  # bottom-right magenta

buf = io.BytesIO()
Image.fromarray(img).save(buf, format="PNG")

print("[kittytest] probing...")
ok = supports_kitty()
print(f"[kittytest] supports_kitty={ok}")
hide_cursor()
transmit_png(buf.getvalue())
print("\r\n[kittytest] image transmitted (id=0) - check for half red/blue, should persist")
