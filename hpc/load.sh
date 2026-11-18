#!/bin/bash

export DATA_DIR="/kyukon/data/gent/courses/2026/ASIP_E092841/input/P3_Denoising_Data"
export PYTHON=python

module load vsc-venv
source vsc-venv --activate --requirements requirements/hpc.requirements --modules requirements/hpc.modules
