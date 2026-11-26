#!/bin/bash
# Read-only: this account's Slurm associations and QOS limits.
sacctmgr -P -n show assoc user=$USER format=account,partition,qos,defaultqos,grptres,maxjobs
sacctmgr -P -n show qos format=name,maxwall,maxtrespu,maxjobspu,grptres 2>&1 | head -20
