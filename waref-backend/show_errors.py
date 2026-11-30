"""Make the API send the real error message to the dashboard (instead of just
"Internal Server Error"). Run once from the waref-backend folder:  python show_errors.py
"""
from pathlib import Path

p = Path("src/api/main.py")
s = p.read_text(encoding="utf-8")
if "_any_error" in s:
    print("Already added - nothing to do.")
    raise SystemExit
s += '''


@app.exception_handler(Exception)
async def _any_error(_, exc: Exception):
    import traceback
    traceback.print_exc()
    msg = str(exc)
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    java = [ln for ln in lines if ln.startswith(("java.", "Caused by", "org.", "py4j.protocol.Py4JError"))
            and ("Exception" in ln or "Error" in ln)]
    other = [ln for ln in lines if "Exception" in ln or "Error" in ln]
    short = (java or other[-1:] or [msg])[0]
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {short[:400]}"})
'''
p.write_text(s, encoding="utf-8")
print("Done. Errors will now show their real message in the dashboard.")
