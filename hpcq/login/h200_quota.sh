#!/bin/bash
# Read-only: every limit that could stop H200 use (account, QOS, association GPU-minute budgets), and usage so far.
for u in "$USER" tapas.pandit; do
  echo "== associations of $u"
  sacctmgr -P show assoc user=$u format=cluster,account,user,partition,qos,defaultqos,grptres,grptresmins,grptresrunmins,maxtres,maxtresmins,maxjobs,maxsubmit,maxwall 2>&1 | head -20
done
echo "== account h200_general (all users)"
sacctmgr -P show assoc account=h200_general format=account,user,qos,grptres,grptresmins,maxtres,maxtresmins,maxjobs 2>&1 | head -20
sacctmgr -P show account h200_general format=account,description,organization withassoc 2>&1 | head -5
echo "== QOS"
sacctmgr -P show qos format=name,priority,flags,maxwall,grptres,grptresmins,maxtrespu,maxtrespa,maxjobspu,maxsubmitpu,usagefactor 2>&1 | grep -iE "^Name|h200|faculty|general" | head -20
echo "== live budgets and use (assoc_mgr)"
scontrol show assoc_mgr accounts=h200_general flags=assoc,qos 2>&1 | grep -E "Account=|QOS=|GrpTRESMins|GrpTRES=|MaxTRESMins|UsageRaw" | head -40
echo "== sshare"
sshare -l -A h200_general -a -o account,user,rawshares,rawusage,grptresmins,tresrunmins 2>&1 | head -15
echo "== this month's H200 GPU-hours by user (sacct)"
sacct -a -X -S $(date +%Y-%m-01) -E now -r h200 --format=user,account,elapsedraw,alloctres%60 -P -n 2>/dev/null \
 | awk -F'|' '{n=0; if (match($4,/gres\/gpu=[0-9]+/)) n=substr($4,RSTART+9,RLENGTH-9); h[$1]+=n*$3/3600} END{for (u in h) printf "%s %.1f\n", u, h[u]}' | sort -k2 -nr | head
