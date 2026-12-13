# Changelog

## Fixes from earlier feedback (Milestone 4)

-   **TA, Milestone 1:** the methods weren't narrated clearly enough; we didn't explain why we chose linear regression or why we use MAE and R².
    Added our reasons for choosing linear regression and an explanation of what RMSE, MAE and R² each measure and why we report them, in the Methods section of `analysis/videogames-regression.qmd`. ([#158](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/158))

-   **TA, Milestone 1 (T1, 4.3):** `CODE_OF_CONDUCT.md` had spelling and grammar errors, the references weren't cited clearly, and behaviours were written as bold text at the start of paragraphs.
    Fixed the wording, added an Attribution section with links to the references, and replaced the bold paragraph openings with real section headers and bulleted lists in `CODE_OF_CONDUCT.md`. Also updated the reporting email address to avoid any misunderstanding caused by a typo. ([#156](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/156))

-   **Peer review, @afrah15 (issue #13, encoding and scaling):** the report didn't say how genres and categories are encoded or which features are scaled.
    The Features section now says genres and categories are multi-hot binary indicators and that price, supported languages and release day are standardized with `StandardScaler`, fit on the training data only, in `analysis/videogames-regression.qmd`. ([#166](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/166))

-   **Peer review, @afrah15 (issue #13, feature availability):** it wasn't clear whether each feature would be known when a prediction is made.
    Added a paragraph to the Features section saying which features can change after release and that the data reflects store pages when collected, not launch day, in `analysis/videogames-regression.qmd`. ([#166](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/166))

-   **TA, Milestone 1 (T7, 5.3):** the Features section called Steam Trading Cards "a consequence of popularity rather than a cause", which reads as a causal claim.
    Reworded it to say the feature is set after a game becomes popular and would leak the outcome, and stated that we make no causal claims about any feature, in `analysis/videogames-regression.qmd`. ([#166](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/166))

- **Peer review, @JASGorospe (P8, Figure 2):** The rationale behind the language-count intervals was unclear.

  Clarified the grouping rationale, the model's language-count cap of 10, unequal interval widths, and sample-size interpretation in `analysis/videogames-regression.qmd`. ([#163](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/163))
- **Milestone 4, @howardzijiesong (issue #148):** The README needed to be updated to reflect the automated Makefile workflow and testing instructions.

  Updated `README.md` to document `make all`, `make clean`, running pytest inside Docker, and publishing the generated report through GitHub Pages. ([#164](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/164))

- **Peer review, @JASGorospe (P7, seed in Methods):** the Methods section stated the random seed value, which is already set as a default in the code.

  Removed the seed value from the data split and cross-validation descriptions in `analysis/videogames-regression.qmd`. ([#168](https://github.com/UBC-MDS-2026-27/DSCI-522-Group-13-Steam-Game-popularity-analysis/pull/168))
