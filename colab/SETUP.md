# Colab GPUs from cloud sessions

Colab runtimes give this project one extra GPU next to the HPC queue (`hpcq/`) and Kaggle.
Checked 26 Nov 2026 on Tanmay's account.

## What we have

- Balance 175.5 compute units (Colab Pro or similar). L4 costs 2.33 units/hour, so about 75 L4-hours [estimate: balance divided by rate].
- L4: 24 GB, 12 vCPU, 52 GB RAM, 236 GB disk. Worked.
- H100: refused, not on this plan. A100, G4, T4: "Service Unavailable" at the time of testing (capacity). Retry A100 when a job needs more than 24 GB.
- Only one GPU runtime at a time: a second L4 was refused while the first ran.
- YouTube needs cookies on both Colab and the cloud container (see below).
- Compute nodes have internet (pip, Hugging Face, GitHub work).

Use Tanmay's rule: no T4s. Default to L4 and pack several jobs into one runtime (run them as parallel processes; 24 GB and 12 CPUs usually fit 2 to 4 judge-inference jobs).

## Save the login project-wide (once, by the person)

Run this in a new notebook at colab.research.google.com (any runtime, CPU is fine):

```python
!pip -q install google-colab-cli
import json, importlib.resources as r
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
f = InstalledAppFlow.from_client_config(json.loads(r.files("colab_cli").joinpath("oauth_config.json").read_text()), PUBLIC_SCOPES, autogenerate_code_verifier=True)
f.redirect_uri = REMOTE_REDIRECT_URI
print(f.authorization_url(prompt="consent", token_usage="remote", access_type="offline")[0])
f.fetch_token(code=input("Paste the code: ").strip())
c = f.credentials
print(json.dumps({"type": "authorized_user", "client_id": c.client_id, "client_secret": c.client_secret, "refresh_token": c.refresh_token}))
```

Open the printed link, approve ("Google Cloud SDK" is expected), paste the code into the box, and copy the last printed line. In Project settings, Cloud environment, gear icon, add an environment variable `COLAB_ADC_JSON` with that line as the value. New sessions pick it up. To revoke it later, remove "Google Cloud SDK" at myaccount.google.com/permissions.

## Sign in from a session

```bash
uv tool install google-colab-cli
PY=~/.local/share/uv/tools/google-colab-cli/bin/python
$PY colab/login.py restore                  # uses $COLAB_ADC_JSON
# if it is not set: $PY colab/login.py start, send the URL to the person,
# then $PY colab/login.py finish 'CODE_THEY_PASTE'
export GOOGLE_APPLICATION_CREDENTIALS=~/.colab-auth/adc.json
colab --auth adc usage
```

Never print or commit `~/.colab-auth/adc.json`; it holds a refresh token.

## YouTube

YouTube blocks anonymous downloads from both the cloud container (HTTP 403 on video data) and Colab ("Sign in to confirm you're not a bot"). The fix is a cookies file from a signed-in browser.

The person, once (use a secondary Google account: YouTube can flag accounts used for bulk downloads):

1. Install the Chrome extension "Get cookies.txt LOCALLY".
2. Open a private window, allow the extension there, sign in to youtube.com, play any video, export cookies for youtube.com, then close the private window (this stops the cookies from rotating).
3. In PowerShell: `[Convert]::ToBase64String([IO.File]::ReadAllBytes("$HOME\Downloads\www.youtube.com_cookies.txt")) | Set-Clipboard`
4. Add an environment variable `YTDLP_COOKIES_B64` with the clipboard as its value, then delete the cookies file.

Use in a session (the same lines work inside a Colab runtime):

```bash
uv tool install "yt-dlp[default]"           # [default] brings the challenge solver
echo "$YTDLP_COOKIES_B64" | base64 -d > ~/.yt-cookies.txt && chmod 600 ~/.yt-cookies.txt
yt-dlp --cookies ~/.yt-cookies.txt --js-runtimes node --sleep-requests 1 --sleep-interval 3 URL
```

Keep the rate low (a few hundred clips a day) so the account is not flagged. Never commit or print the cookies.

## Use

Always pass `--auth adc` and a session name.

```bash
colab --auth adc new -s job1 --gpu L4
colab --auth adc install -s job1 torch torchaudio
colab --auth adc upload -s job1 local.tar /content/local.tar
colab --auth adc exec -s job1 -f script.py      # .py or .ipynb, runs in the kernel
colab --auth adc download -s job1 /content/out.csv ./out.csv
colab --auth adc stop -s job1                   # always stop: idle runtimes burn units
colab --auth adc sessions                       # what is running
```

`exec` blocks until the code finishes, so run long jobs in the background (`run_in_background`) and save results to `/content` often; a runtime can be reclaimed. Check `colab --auth adc usage` before and after a run and record the units spent in the project journal.
