#!/bin/bash
# MFA phone alignment for the viseme test, after 17_viseme_windows has written $RESULTS/viseme_windows.csv.
# CPU only (no GPU needed for MFA; whisper uses DEVICE). Steps: MFA env + models, corpus, align, features, 19.
# Env: PY (main env python with faster-whisper, pyopenjtalk), WORK (holds versions/), RESULTS, OUT,
#      MFA_ENV (default $WORK/mfa_env), MAMBA (micromamba or conda binary), DEVICE (cuda|cpu).
# Tested 26 Nov 2026 on 35 clips: about 3 min end to end on 4 CPU cores after downloads.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MFA_ENV=${MFA_ENV:-$WORK/mfa_env}; M=$WORK/mfa_models; C=$WORK/mfa_corpus
export MFA_ROOT_DIR=$WORK/mfa_root PATH="$MFA_ENV/bin:$PATH"   # MFA calls kaldi and openfst binaries from its env
if [ ! -x "$MFA_ENV/bin/mfa" ]; then
  "${MAMBA:-micromamba}" create -y -q -p "$MFA_ENV" -c conda-forge montreal-forced-aligner=3.4.5 python=3.11
fi
mkdir -p "$M"; REL=https://github.com/MontrealCorpusTools/mfa-models/releases/download
[ -f "$M/en.zip" ]  || curl -sSL -o "$M/en.zip"  $REL/acoustic-english_us_arpa-v3.0.0/english_us_arpa.zip
[ -f "$M/en.dict" ] || curl -sSL -o "$M/en.dict" $REL/dictionary-english_us_arpa-v3.0.0/english_us_arpa.dict
if [ ! -f "$M/ja_nolang.zip" ]; then
  # The Japanese model asks for a sudachi tokenizer. We pass our own word ids and dictionary,
  # so we mark the model's language as unknown to skip tokenisation. Acoustics are unchanged.
  curl -sSL -o "$M/ja.zip" $REL/acoustic-japanese_mfa-v3.0.0/japanese_mfa.zip
  (cd "$M" && rm -rf japanese_mfa && unzip -q ja.zip && "$PY" -c "
import json; p='japanese_mfa/meta.json'; m=json.load(open(p)); m['language']='unknown'; json.dump(m, open(p, 'w'))" \
   && zip -qr ja_nolang.zip japanese_mfa)
fi
rm -rf "$C"
"$PY" "$HERE/20_mfa_phones.py" corpus --results "$RESULTS" --versions "$WORK/versions" --corpus "$C"
for L in en ja; do
  [ -d "$C/$L" ] || continue
  if [ $L = en ]; then D=$M/en.dict; A=$M/en.zip; else D=$C/ja_dict.txt; A=$M/ja_nolang.zip; fi
  "$MFA_ENV/bin/mfa" align "$C/$L" "$D" "$A" "$C/${L}_out" --clean --beam 100 --retry_beam 400 -j "${NJ:-4}" -q
done
"$PY" "$HERE/20_mfa_phones.py" features --results "$RESULTS" --corpus "$C" --out "$OUT"
"$PY" "$HERE/19_viseme_match.py" --results "$OUT"
