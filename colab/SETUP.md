# Colab GPUs from cloud sessions

Colab runtimes give this project one extra GPU next to the HPC queue (`hpcq/`) and Kaggle.
Checked 26 Nov 2026 on Tanmay's account.

## What we have

- Balance 175.5 compute units (Colab Pro or similar). L4 costs 2.33 units/hour, so about 75 L4-hours [estimate: balance divided by rate].
- L4: 24 GB, 12 vCPU, 52 GB RAM, 236 GB disk. Worked.
- H100: refused, not on this plan. A100, G4, T4: "Service Unavailable" at the time of testing (capacity). Retry A100 when a job needs more than 24 GB.
- Only one GPU runtime at a time: a second L4 was refused while the first ran.
- YouTube does not work from Colab either: yt-dlp gets "Sign in to confirm you're not a bot". Download clips elsewhere and upload them.
- Compute nodes have internet (pip, Hugging Face, GitHub work).

Use Tanmay's rule: no T4s. Default to L4 and pack several jobs into one runtime (run them as parallel processes; 24 GB and 12 CPUs usually fit 2 to 4 judge-inference jobs).

## Sign in (once per session, about one minute of the person's time)

```bash
uv tool install google-colab-cli            # or: pip install google-colab-cli
PY=~/.local/share/uv/tools/google-colab-cli/bin/python
$PY colab/login.py restore                  # works if COLAB_ADC_JSON is set in the environment
# otherwise:
$PY colab/login.py start                    # send this URL to the person
$PY colab/login.py finish 'CODE_THEY_PASTE' # the code is single use and useless without state.json
export GOOGLE_APPLICATION_CREDENTIALS=~/.colab-auth/adc.json
colab --auth adc usage
```

The consent screen says "Google Cloud SDK": the official CLI reuses that public OAuth client. Never print or commit `~/.colab-auth/adc.json`; it holds a refresh token.

To skip the sign-in in every future session, the person can store the login as an environment variable `COLAB_ADC_JSON` (Project settings, Cloud environment, gear icon). They get the value by running `login.py start` and `login.py finish CODE --print` on their own machine (Linux, macOS or WSL; the CLI does not support plain Windows).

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
