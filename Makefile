# ====
# ALL
# ====

export OUT_DIR		:= out
SRC_DIR			:= src

.PHONY: all clean purge

all: train

clean:
	rm -rf $(OUT_DIR)
	find $(SRC_DIR) -type d -name __pycache__ -prune -exec rm -rf {} +

purge: clean venv-purge
	rm -rf venvs

# =====
# VENV
# =====

VENV_DIR			:= .venv
export PYTHON			?= $(VENV_DIR)/bin/python

REQUIREMENTS_FILE_COMMON	:= requirements/local.requirements
REQUIREMENTS_FILE_BOI		:= requirements/boi.requirements

.PHONY: venv-install-boi venv-purge

venv-install-boi:
	python -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/python -m pip install --force-reinstall -r $(REQUIREMENTS_FILE_BOI)
	$(VENV_DIR)/bin/python -m pip install -r $(REQUIREMENTS_FILE_COMMON)

venv-purge:
	rm -rf $(VENV_DIR)

# =====
# DATA
# =====

VSC_URL			:= login.hpc.ugent.be
VSC_INPUT_DIR		:= /kyukon/data/gent/courses/2026/ASIP_E092841/input

export DATA_DIR		?= data

.PHONY: data-download

data-download:
	@ read -p "Enter username [vsc.....]: " username; \
	rsync -avz --exclude='venvs/' $$username@$(VSC_URL):$(VSC_INPUT_DIR)/P3_Denoising_Data/ $(DATA_DIR)

# =========
# NOTEBOOK
# =========

F_NOTEBOOK	:= $(SRC_DIR)/visualize.ipynb

.PHONY: notebook

notebook:
	$(PYTHON) -m notebook $(F_NOTEBOOK)

# =========
# TRAINING
# =========

export CHECKPOINTS_DIR		:= $(OUT_DIR)/checkpoints

export WANDB_PROJECT		:= asip-3b
export WANDB_DIR		:= $(OUT_DIR)/wandb

export NUM_WORKERS		?= $(shell echo $$(( $$(nproc) - 1 )))
export PREFETCH_FACTOR		?= 2

export EPOCHS			?= 10
export BATCH_SIZE		?= 8

MAIN_PY		:= $(SRC_DIR)/train/main.py
TEST_PY		:= $(SRC_DIR)/test.py

# ignore MIOpen warnings
export MIOPEN_LOG_LEVEL		:= 3

.PHONY: train test
.PHONY: eval eval-qualitative-fdg eval-quantitative-fdg eval-qualitative-psma eval-quantitative-psma

train:
	$(PYTHON) $(MAIN_PY)

test:
	$(PYTHON) $(TEST_PY)

eval: eval-qualitative-fdg eval-qualitative-psma eval-quantitative-fdg eval-quantitative-psma

eval-qualitative-fdg:
	$(PYTHON) $(SRC_DIR)/train/eval_qualitative_fdg.py

eval-quantitative-fdg:
	$(PYTHON) $(SRC_DIR)/train/eval_quantitative_fdg.py

eval-qualitative-psma:
	$(PYTHON) $(SRC_DIR)/train/eval_qualitative_psma.py

eval-quantitative-psma:
	$(PYTHON) $(SRC_DIR)/train/eval_quantitative_psma.py
