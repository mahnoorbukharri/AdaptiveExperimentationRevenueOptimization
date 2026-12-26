.PHONY: data analysis notebooks report test all
data:
	python scripts/download_data.py
analysis:
	python scripts/run_analysis.py
notebooks:
	python scripts/build_notebooks.py
report:
	python scripts/build_report.py
	quarto render report/report.qmd
test:
	python -m pytest -q
all: data analysis notebooks report test
