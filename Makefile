# Makefile for the Steam game review-count analysis.
#
# Run it inside the container, from the root of the repository:
#   docker compose run --rm analysis-env make all     # run everything
#   docker compose run --rm analysis-env make clean   # delete what it made
#
# Our Dockerfile has no ENV PATH line for /opt/venv, so every Python and
# Quarto command starts with `uv run`, as we type them in the container.
# Grouped targets (&:) need GNU Make 4.3 or newer.

REPORT_QMD  = analysis/videogames-regression.qmd
REPORT_BIB  = analysis/references.bib
REPORT_HTML = analysis/videogames-regression.html
RAW         = data/raw/steam_games.parquet
PROCESSED   = data/processed
RESULTS     = results

# Only group names are phony; every other target is a real file.
.PHONY: all clean publish

# If a command fails, delete the file it was writing, so a half-made
# or invalid file never looks up to date on the next run.
.DELETE_ON_ERROR:

# all: run the whole analysis, from download to the published report.
all: publish

# Download the raw data from Hugging Face and validate it.
# --force-download: the script skips the download when the file exists,
# which would leave the file older than the script; Make has already
# decided a download is needed, so download again.
$(RAW): scripts/download_data.py src/download_data.py src/validate_raw_data.py
	uv run python scripts/download_data.py --raw-file $(RAW) --force-download

# Clean the raw data, then split it 80/20 into train and test.
# &: means one run of the script makes all four files.
$(PROCESSED)/steam_games_cleaned.csv $(PROCESSED)/steam_games_drop_ledger.csv \
$(PROCESSED)/steam_games_train.csv $(PROCESSED)/steam_games_test.csv &: \
		$(RAW) scripts/process_data.py src/clean_data.py
	uv run python scripts/process_data.py --raw-file $(RAW) \
		--processed-dir $(PROCESSED)

# Exploratory analysis on the training set: one table and two figures.
$(RESULTS)/training_summary.csv $(RESULTS)/review_distribution.png \
$(RESULTS)/language_reviews.png &: \
		$(PROCESSED)/steam_games_train.csv scripts/eda.py src/summarize_training_data.py
	uv run python scripts/eda.py --train-file $(PROCESSED)/steam_games_train.csv \
		--results-dir $(RESULTS)

# Fit the mean baseline and the linear regression, cross-validate them,
# score them on the test set, and draw the prediction-accuracy figure.
$(RESULTS)/cv_metrics.csv $(RESULTS)/test_metrics.csv \
$(RESULTS)/prediction_accuracy_by_group.csv $(RESULTS)/prediction_accuracy.png &: \
		$(PROCESSED)/steam_games_train.csv $(PROCESSED)/steam_games_test.csv \
		scripts/fit_model.py src/prepare_features.py
	uv run python scripts/fit_model.py \
		--train-file $(PROCESSED)/steam_games_train.csv \
		--test-file $(PROCESSED)/steam_games_test.csv \
		--results-dir $(RESULTS) --seed 1234

# Render the report. It depends on the .qmd and on every table, figure
# and data file the report reads or shows.
$(REPORT_HTML): $(REPORT_QMD) $(REPORT_BIB) \
		$(RESULTS)/training_summary.csv $(RESULTS)/review_distribution.png \
		$(RESULTS)/language_reviews.png $(RESULTS)/cv_metrics.csv \
		$(RESULTS)/test_metrics.csv $(RESULTS)/prediction_accuracy_by_group.csv \
		$(RESULTS)/prediction_accuracy.png $(PROCESSED)/steam_games_test.csv
	uv run quarto render $(REPORT_QMD)

# publish: copy the rendered report to docs/index.html for GitHub Pages.
# docs/index.html is a real file, so it is copied only when the report changed.
publish: docs/index.html

docs/index.html: $(REPORT_HTML)
	mkdir -p docs
	cp $(REPORT_HTML) docs/index.html

# clean: delete everything the pipeline made, so `make all` starts fresh.
# It keeps docs/: GitHub Pages serves the report from it, and the next
# `make all` replaces it. It also keeps data/raw/README.md.
clean:
	rm -f $(RAW) $(RAW).part
	rm -f $(PROCESSED)/steam_games_cleaned.csv $(PROCESSED)/steam_games_drop_ledger.csv
	rm -f $(PROCESSED)/steam_games_train.csv $(PROCESSED)/steam_games_test.csv
	rm -f $(RESULTS)/training_summary.csv $(RESULTS)/review_distribution.png
	rm -f $(RESULTS)/language_reviews.png $(RESULTS)/cv_metrics.csv
	rm -f $(RESULTS)/test_metrics.csv $(RESULTS)/prediction_accuracy_by_group.csv
	rm -f $(RESULTS)/prediction_accuracy.png
	rm -f $(REPORT_HTML)
	rm -rf analysis/videogames-regression_files
