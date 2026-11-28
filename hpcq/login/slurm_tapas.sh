#!/bin/bash
# Read-only: limits of the faculty account tapas.pandit and what is running under it now.
sacctmgr -P -n show assoc account=tapas.pandit format=account,user,partition,qos,grptres,grptresmins,maxjobs,maxsubmit
echo "== assoc_mgr (tapas.pandit)"
scontrol show assoc_mgr accounts=tapas.pandit flags=assoc 2>&1 | grep -E "Account=|GrpTRES|MaxJobs|MaxTRES" | cut -c1-600 | head -12
echo "== qos faculty"
scontrol show assoc_mgr qos=faculty flags=qos 2>&1 | grep -E "MaxTRES|MaxJobs|MaxSubmit|GrpTRES|MaxWall|Priority" | cut -c1-400 | head
echo "== sshare"
sshare -l -A tapas.pandit -o account,user,grptresmins,tresrunmins,rawusage 2>&1 | head -12
echo "== squeue under tapas.pandit"
squeue -A tapas.pandit -o "%.8i %.10u %.12P %.20j %.8T %.10M %.12b %R" 2>&1 | head -40
echo "== nodes"
sinfo -N -o "%N %P %G %T %c %m" 2>&1 | head -20
