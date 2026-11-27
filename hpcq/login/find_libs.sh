#!/bin/bash
# Read-only: list libstdc++ copies under scratch envs and the GLIBCXX versions they carry.
for d in /scratch/tanmay.mohan.ug24/indicsync_v2/envs /scratch/tanmay.mohan.ug24/indicsync_v2/mfa_env /scratch/tanmay.mohan.ug24/indicsync_v2/cache/uvpy; do
  find "$d" -maxdepth 6 -name 'libstdc++.so.6*' 2>/dev/null | while read f; do
    echo "$f $(strings "$f" 2>/dev/null | grep -c '^GLIBCXX_3.4.3[2-9]')"; done
done
echo "system:"; strings /lib64/libstdc++.so.6 | grep '^GLIBCXX_3.4.3' | tail -2
