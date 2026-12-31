# Short names for the common commands. Run from labs/:  make eval M=m6
# M is the module folder. IMPL is optional: a score_record file of your own.
# BUNDLES is optional: a folder of incident bundles to score against, besides the built-in ones (module 13 uses shared/bundles/v1/val).
# FT is how the ft command is run. On a laptop it is "uv run ft"; in a notebook session, where the packages are installed
# without uv, write FT=ft after the make command.
M ?= m6
IMPL ?=
BUNDLES ?=
FT ?= uv run ft

.PHONY: eval
eval:
	@for f in $(M)/work/predictions/*.jsonl; do \
	  $(FT) eval --pred $$f $(if $(IMPL),--impl $(IMPL)) $(if $(BUNDLES),--bundles $(BUNDLES)) || exit $$?; echo; \
	done

# make data M=m8 [IMPL=file]: build the records of every recorded incident into mN/work/data/, then check them.
# IMPL is optional: a build_record file of your own.
.PHONY: data
data:
	@mkdir -p $(M)/work/data
	uv run ft data build $(if $(IMPL),--impl $(IMPL)) --out $(M)/work/data/records.jsonl
	uv run ft data check $(M)/work/data/records.jsonl

# make baseline M=m9 [PROMPT=file]: run the two baseline systems on the validation set into mN/work, then score them.
# PROMPT is optional: a system prompt of your own for B1. The model must be running (uv run ft serve).
PROMPT ?=
.PHONY: baseline
baseline:
	uv run ft predict --system B0 --split val --out $(M)/work
	uv run ft predict --system B1 --split val --out $(M)/work $(if $(PROMPT),--prompt-file $(PROMPT))
	$(MAKE) eval M=$(M)

# make train M=m13 [RESUME=1]: train with the config in mN/work/train.json. RESUME=1 continues from the latest checkpoint.
# In a notebook session: make train M=m13 FT=ft
RESUME ?=
.PHONY: train
train:
	$(FT) train --config $(M)/work/train.json $(if $(RESUME),--resume)
