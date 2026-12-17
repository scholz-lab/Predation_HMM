#!/bin/bash
workdir=/gpfs/soma_fs/scratch/src/boeger/LB015/base_ted_btrdurpriors_WTmixed_long
#workdir=/gpfs/soma_fs/home/boeger/code/HHMM/logs
for i in 31269343 31269344 31269345 #28510158 28510159 28510160 28510161 28510162 28510163 28510164 28510167 #28510170
do
    for f in $(find $workdir/*$i*)
    do
        newf=${f//modemallw/long}
        echo $f $newf
        mv $f $newf
    done
done