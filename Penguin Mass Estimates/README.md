# Penguin Mass Estimates

Adding species to a flipper length regression cut mean absolute body mass error from 326 to 297 grams across 119 penguins. Only Chinstraps saw lower error.
<!-- portfolio-tech: Python, NumPy, Matplotlib -->

<!-- daily-project: 2026-12-30 -->

## Where did the improvement come from?

Imagine a field notebook with flipper lengths and species recorded but a blank mass column. How much would species help fill it in? Here we hide a full season of known masses, estimate them and check the answers.

![Mean absolute error for three estimators and paired changes for each species. The Chinstrap improvement outweighs small increases in the other two groups.](errors.png)

Read the first row, then the three rows below it. The model with species saved **28.7 g per bird** in mean absolute error (MAE). The 24 Chinstraps accounted for the entire net gain. Their MAE fell by **175.0 g**. The increases of 11.7 g for Adélies and 4.1 g for Gentoos were small enough that both bootstrap intervals included zero.

The length-only model overestimated Chinstrap mass by **384.0 g** on average. Allowing species to shift the fitted line reduced that signed bias to **167.6 g**. Even the training median for Chinstraps beat the length-only model on that group. The next field check would be to weigh another season of Chinstraps and see whether the remaining bias persists.

## How to reproduce it

Use Python 3.12. From this folder, run the following in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python analysis.py
```

The last command fetches the [pinned CSV](https://raw.githubusercontent.com/allisonhorst/palmerpenguins/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv) and verifies its SHA-256 before parsing. For offline use, save that exact file without converting line endings and run `python analysis.py --csv penguins.csv`. The tests are offline. The published analysis used the local CSV option with the same verified bytes.

- [analysis.py](analysis.py) generates [errors.png](errors.png) and [results.json](results.json) in the working directory.
- The JSON includes training medians, coefficients, error and bias in grams, paired intervals, input digest and seed. It uses the original species spelling `Adelie`.
- [test_analysis.py](test_analysis.py) covers the checksum, missing values, temporal separation, known coefficients, unseen species, changed test outcomes, rank deficiency and paired weighting.

## Evaluation design

1. **Split by year.** Of 344 observations, two lack the required measurements. Keep birds with missing sex because the models never use it. Fit on 223 records from 2007–08 and evaluate once per bird on 119 records from 2009. No parameter selection uses 2009.
2. **Compare three estimates.** The baseline uses each species’ training median. One ordinary least squares model uses flipper length alone. The second adds species indicators with Adélie as the reference, allowing different intercepts with a shared slope. Subtracting 200 mm from length makes the intercepts interpretable at a common length, which can be outside a species’ observed range.
3. **Score the same birds.** MAE averages absolute deviations. Bias averages predicted minus observed mass. For each bird subtract the adjusted model’s absolute error from the length-only model’s absolute error. Positive means improvement. Use full precision before rounding and weight the overall estimate by bird count.
4. **Quantify uncertainty.** Resample paired differences with replacement within each species, preserving sample counts for 10,000 draws with seed 3030. The overall 95% percentile interval is **16.0 to 40.0 g**. It conditions on the fitted models and the 2009 species mix. The species intervals are exploratory and unadjusted for multiple comparisons.

## Scope and provenance

The evaluation covers one later year in the same archipelago. It assumes independent records within species and does not capture colony clustering, training variability or shifts in species mix. Species and island are partly confounded. The results cannot establish a biological cause or validate estimates for other colonies, years or birds whose mass is missing for systematic reasons.

Kristen Gorman and Palmer Station LTER collected the field observations. This project uses the simplified **CC0** data from Horst, Hill and Gorman (2020), [palmerpenguins](https://doi.org/10.5281/zenodo.3960218) ([license](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/DESCRIPTION)). See [Gorman, Williams and Fraser (2014)](https://doi.org/10.1371/journal.pone.0090081) and the Environmental Data Initiative records for [Adélie](https://doi.org/10.6073/pasta/98b16d7d563f265cb52372c8ca99e60f), [Gentoo](https://doi.org/10.6073/pasta/7fca67fb28d56ee2ffa3d9370ebda689) and [Chinstrap](https://doi.org/10.6073/pasta/c14dfcfada8ea13a17536e73eb6fbe9e). The raw data are retrieved separately.

**AI assistance.** An AI assistant prepared this project for Muhammad Usaid, including the analysis design, Python implementation, tests, execution, written interpretation and caption. The cover is AI-generated artwork. The quantitative chart is drawn by Matplotlib from the computed results. Only the small test fixtures are synthetic.

<!-- linkedin-date: 2026-12-30 -->
