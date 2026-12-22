"""Behaviour of the media lockdown on the installed SGLang: every shared and model-specific source resolver must
refuse local paths, file:// URIs and remote URLs (public, private and loopback), and still take inline data."""
import base64, importlib, io, sys, tempfile
from sglang.srt.multimodal import media_io
from PIL import Image

buf = io.BytesIO(); Image.new("RGB", (8, 8), (200, 30, 90)).save(buf, "PNG"); png = buf.getvalue()
f = tempfile.NamedTemporaryFile(suffix=".png"); f.write(png); f.flush()
bad = 0
def refused(name, fn, src):
    global bad
    try: fn(src)
    except ValueError as e: print(f"ok   {name} refused: {str(e)[:80]}"); return
    except Exception as e: print(f"FAIL {name}: {type(e).__name__} {str(e)[:120]}"); bad += 1; return
    print(f"FAIL {name}: accepted"); bad += 1
media_io.configure_media_url_security(["remote-media-disabled.invalid"], allow_local_files=False)
data = "data:image/png;base64," + base64.b64encode(png).decode()
remote = ["http://127.0.0.1:9/x.png", "http://169.254.169.254/latest", "http://192.0.2.1/x.png"]
loaders = {"load_image": media_io.load_image, "load_video": media_io.load_video, "load_audio": media_io.load_audio}
i2 = importlib.import_module("sglang.srt.multimodal.inkling2.processor")
from sglang.srt.multimodal.inkling2.image_processing import Inkling2ImageProcessor
ip = Inkling2ImageProcessor()
loaders["inkling2"] = lambda s: ip.preprocess([i2._resolve_image(s)])
from sglang.srt.multimodal.processors.transformers_auto import _enforce_delegated_media_source_policy
loaders["transformers_auto video"] = _enforce_delegated_media_source_policy
for n, fn in loaders.items():
    for s in [f.name, "file://" + f.name, *remote]: refused(f"{n} {s.split('/tmp')[0] or 'path'}", fn, s)
try: media_io.load_image(data); ip.preprocess([i2._resolve_image(data)]); print("ok   inline data accepted")
except Exception as e: print("FAIL inline data", type(e).__name__, e); bad += 1
print("MEDIA POLICY", "PASS" if not bad else f"{bad} FAILURES"); sys.exit(bool(bad))
