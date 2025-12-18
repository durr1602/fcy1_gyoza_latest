#!/usr/bin/bash
# This script will run 10 times foldX RepairPDB 
# Runs are parallelise per PDB file

# Function to display usage instructions
usage() {
  echo "Usage: $(basename $0) [-h] [-i] [-o] -p PDB [-n NUM_PROCESSES] [--mem 1G] [--time 1-00:00:00]"
  echo "Options:"
  echo "  -o, --out     Output directory (default: current directory/repair)"
  echo "  -p, --pdb     PDB directory (default: current directory/pdb)"
  echo "  -n, --np      Number of process ask for slurm (default: 20)"
  exit 1
}

# Deal with command line argument
VALID_ARGS=$(getopt -o o:p:n: --long out:,pdb:,np: -- "$@")
if [[ $? != 0 ]]; then
    exit 1;
fi

eval set -- "$VALID_ARGS"

# Default values for variables
OUTPUT_DIR=$PWD/repair
PDB=$PWD/pdb
NUM_PROCESSES=20

while true; do
  case "$1" in
    -o | --out ) OUTPUT_DIR="$2"; shift 2;;
    -p | --pdb ) PDB="$2"; shift 2;;
    -n | --np ) NUM_PROCESSES="$2"; shift 2;;
    * ) break ;;
  esac
done

# Activate mamba mutatex environement
source /home/alicia-pageau/miniforge3/etc/profile.d/conda.sh
source /home/alicia-pageau/miniforge3/etc/profile.d/mamba.sh
mamba activate mutatex


# Loop through all *_formated.pdb files in the specified directory
for pdb_file in $PDB/FCY1Cn_homodimer_formated_v2.pdb; do
    prot=$(basename "$pdb_file" .pdb)
    echo ${prot}

    mkdir -p "$OUTPUT_DIR/${prot}_repair"
    cp "$pdb_file" "$OUTPUT_DIR/${prot}_repair"
    cd "$OUTPUT_DIR/${prot}_repair"

    # Start the first repair run
    foldx5 --command=RepairPDB --pdb="${prot}.pdb" \
            --ionStrength=0.05 \
            --temperature=298 \
            --pH=7 \
            --water=-CRYSTAL \
            --vdwDesign=2 \
            --pdbHydrogens=false \
            --pdbWaters=true \
            --complexWithDNA=false

    wait

    mv "${prot}_Repair.pdb" "${prot}_1.pdb"

    # Reuse predicted water molecules for further repairs
    for j in {2..10}; do
        prev=$((j-1))
        foldx5 --command=RepairPDB --pdb="${prot}_${prev}.pdb" \
                --ionStrength=0.05 \
                --temperature=298 \
                --pH=7 \
                --water=-CRYSTAL \
                --vdwDesign=2 \
                --pdbHydrogens=false \
                --pdbWaters=true \
                --complexWithDNA=false

        wait
            
        mv "${prot}_${prev}_Repair.pdb" "${prot}_${j}.pdb"
    done
done

mamba deactivate
