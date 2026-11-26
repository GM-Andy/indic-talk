#!/bin/bash
# Read-only: this account's Slurm associations and QOS limits.
sacctmgr -P -n show assoc user=$USER format=account,partition,qos,defaultqos,grptres,maxjobs
sacctmgr -P -n show qos format=name,maxwall,maxtrespu,maxjobspu,grptres 2>&1 | head -20
echo "== GRES-minute budgets and use (assoc_mgr)"
scontrol show assoc_mgr users=$USER flags=assoc 2>&1 | grep -E "Account=|GrpTRESMins|GrpTRESRunMins|QOS=" | head -30
sshare -l -u "$USER" -o account,user,grptresmins,tresrunmins,rawusage 2>&1 | head -10
