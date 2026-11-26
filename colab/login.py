"""Headless sign-in for the Google Colab CLI, split into two steps so an agent
can hand the URL to a person and finish later.

  python login.py start           # prints a Google sign-in URL
  python login.py finish CODE     # exchanges the code, writes ~/.colab-auth/adc.json
  python login.py finish CODE --print   # same, and prints the JSON (only on your own machine)
  python login.py interactive     # start + prompt for the code + finish --print (one shot)
  python login.py restore         # writes ~/.colab-auth/adc.json from $COLAB_ADC_JSON

Then use the CLI with:
  export GOOGLE_APPLICATION_CREDENTIALS=~/.colab-auth/adc.json
  colab --auth adc usage

Needs the google-colab-cli package (it ships the public OAuth client config).
Run it with that package's interpreter, e.g.
  ~/.local/share/uv/tools/google-colab-cli/bin/python login.py start
"""
import base64
import importlib.resources as res
import json
import os
import sys

from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
from google_auth_oauthlib.flow import InstalledAppFlow

DIR = os.path.expanduser("~/.colab-auth")
STATE = os.path.join(DIR, "state.json")
ADC = os.path.join(DIR, "adc.json")


def _flow(**kw):
    cfg = json.loads(res.files("colab_cli").joinpath("oauth_config.json").read_text())
    f = InstalledAppFlow.from_client_config(cfg, PUBLIC_SCOPES, **kw)
    f.redirect_uri = REMOTE_REDIRECT_URI
    return f


def _write(path, text):
    os.makedirs(DIR, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


def start():
    f = _flow(autogenerate_code_verifier=True)
    url, state = f.authorization_url(prompt="consent", token_usage="remote",
                                     access_type="offline")
    _write(STATE, json.dumps({"verifier": f.code_verifier, "state": state}))
    print(url)


def finish(code, show=False):
    st = json.load(open(STATE))
    f = _flow(state=st["state"], code_verifier=st["verifier"])
    f.fetch_token(code=code.strip())
    c = f.credentials
    adc = json.dumps({"type": "authorized_user", "client_id": c.client_id,
                      "client_secret": c.client_secret, "refresh_token": c.refresh_token})
    _write(ADC, adc)
    os.remove(STATE)
    print(f"saved {ADC}")
    if show:
        print(adc)


def restore():
    v = os.environ.get("COLAB_ADC_JSON", "").strip()
    if not v:
        sys.exit("COLAB_ADC_JSON is not set; run `start` and `finish` instead")
    if not v.startswith("{"):
        v = base64.b64decode(v).decode()
    json.loads(v)
    _write(ADC, v)
    print(f"saved {ADC}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["start"]:
        start()
    elif a[:1] == ["finish"] and len(a) >= 2:
        finish(a[1], show="--print" in a)
    elif a[:1] == ["interactive"]:
        start()
        finish(input("Paste the code: "), show=True)
    elif a[:1] == ["restore"]:
        restore()
    else:
        sys.exit(__doc__)
