#!/usr/bin/bash

cd $HOME/Documents/antifungal_project/top_candidates

for i in `ls **/pdb/*.pdb`
do
    freesasa $i --format=rsa --output ${i%%/*}/output/$(basename ${i%%.*})_rsa.txt
done
