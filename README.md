# Explainable territory rating: territory factors with a GLM, credibility and a boosted model

Explainable territory rating means you can say why a territory got its factor. This Python package builds territory factors from road traffic features with a Poisson GLM, then mixes in each territory's own record by credibility. Every factor splits into one multiplier per reason. A boosted model runs on the same features, so you can see what the simpler model costs you.

The worked example uses public data for Los Angeles County. There is no public policy or claims data for this job, so the target is **fatal crashes per vehicle-mile**. That is not a claims cost. The factors are not a rate filing.

```bash
git clone https://github.com/lovedata1983-hash/explainable-territory-rating.git && cd explainable-territory-rating
pip install -e ".[dev]"
```

```python
import territory_rating as tr

segments = tr.load_hpms('CA', 37)                                   # traffic per road section, Los Angeles County
crashes = tr.load_fars([2020, 2021, 2022, 2023], state_fips=6, county_fips=37)

table = tr.add_crashes(tr.territory_features(segments, resolution=7), crashes, years=4)
model = tr.fit_glm(table)
factors = tr.factor_table(model, table)                             # one row per territory, one column per reason
```

The first call downloads the county's road sections (a few minutes) and about 33 MB of crash data per year into `data/raw`.

## Who is this for?

Actuaries and pricing data scientists who have to explain a territory factor to a colleague or a regulator. Use it to:

- Build territory factors from road features with a GLM and credibility
- Show which features push one factor up or down
- Compare the GLM with a boosted model before you choose

## How do you explain one territory's factor?

Multiply its parts. Territory T1001 had 16 fatal crashes in four years. The GLM expected 5.2.

| Part | Multiplier |
|:--|--:|
| Base: a territory with average roads, against the county rate | 0.90 |
| Daily traffic per mile of road is lower than average | 1.61 |
| No freeway traffic | 0.86 |
| Share of traffic on principal arterials | 1.09 |
| Share of traffic on surface streets with six or more lanes | 0.89 |
| Measured road miles per square mile | 1.04 |
| Own record, at 69% credibility | 2.43 |
| **Factor** | **3.09** |

The product is exact, apart from rounding in the table. Most of this factor comes from the territory's own record: the road features alone give 1.27. All 1,154 territories are in `results/la_territory_factors.csv`, with the same parts for the boosted model.

Territories are H3 cells at resolution 7, about 2 square miles each. They get neutral labels (T0001, T0002 and so on). To use your own territories, pass polygons as `zones` and the name of their id column as `key`.

## Does a boosted model beat the GLM?

Not on this data, once both use the territory's own record. The models were fitted on 2020 to 2023 and tested on the fatal crashes of 2024. The numbers are Poisson deviance. Lower is better.

| Method | 1,154 territories (resolution 7) | 250 territories (resolution 6) |
|:--|--:|--:|
| One rate for the county | 1,295 | 493 |
| GLM on road features | 1,132 | 370 |
| Boosted model on road features | 1,108 | 304 |
| Own record with credibility, no features | 1,064 | 289 |
| **GLM and own record** | **992** | **258** |
| **Boosted model and own record** | **995** | **257** |

Compare within a column. Each method is scaled to the same 2024 total, so the test is about the split over territories.

- **Features and own record work best together.** Adding the GLM to plain credibility cut the deviance by 7% at resolution 7. The 95% interval of that gain, from resampling territories, leaves out zero.
- **The GLM and the boosted model end level.** The interval of their difference includes zero at both sizes.
- **For a territory without history the features still help.** We left out whole areas, fitted on the rest and predicted the gap. The GLM had 21% less deviance than one county rate and the boosted model 20% less (`results/la_new_areas.csv`, resolution 7).

The boosted settings were picked on 2020 to 2023 with the same left-out areas, so its score for new areas is slightly flattering. The 2024 crashes played no part in any choice.

## What drives the factors?

| Feature | Change | Effect on the rate in the GLM | 95% interval |
|:--|:--|--:|:--|
| Daily traffic per mile of road | doubled | -39% | -45% to -33% |
| Share of traffic on principal arterials | +10 points | +9% | +5% to +13% |
| Share of traffic on wide surface streets | +10 points | -5% | -9% to 0% |
| Share of traffic on freeways | +10 points | +3% | -1% to +7% |
| Road miles per square mile | +1 | +2% | +1% to +4% |

**The two models disagree about freeways.** In the 273 territories where freeways carry more than half of the traffic, the GLM raises the rate by 8% on average and the boosted model lowers it by 7%. Freeway share moves together with traffic per mile (correlation 0.64), so each model splits the credit its own way (`results/la_freeway_effect.csv`). Both predict about equally well. A breakdown tells you what the model did. It does not prove a cause. Before you tell anyone "freeways raise the rate", check that the interval leaves out zero and that a second model agrees.

`explain_boosted()` computes exact Shapley values on the log rate by trying every subset of features. The result has the same form as the GLM table: a base and one multiplier per feature.

## How credibility is applied

Plain credibility pulls a small territory toward the county rate. Here it pulls toward what the GLM expects for roads like these (Buhlmann-Straub on actual over expected crashes):

- `credibility` = expected / (expected + K), with K estimated from the data
- `own_record` = credibility × actual / expected + (1 - credibility)
- `factor` = GLM factor × `own_record`

With the GLM the median credibility is 0.38, against 0.62 without features. The features explain part of the difference between territories, so less is left for the record to explain.

## What this cannot show

- **Claims cost.** Fatal crashes are rare and severe. Fender benders, theft, weather and repair costs follow other patterns. Fit the models on your own claim counts and earned exposure before you draw any pricing conclusion.
- **Where drivers live.** Crashes and traffic are counted where they happen. Insurers rate by where the car is garaged, while the people who live there drive elsewhere too.
- **A pure traffic effect.** The public traffic file leaves out most local streets. Crashes there count in the rate while their traffic does not, which raises rates in quiet areas and is part of the large traffic effect above. Traffic is also in the denominator of the rate, so errors in it create some of that effect.
- **Extreme factors.** The factors run from 0.19 to 19.36. The highest one is a cell with 2 crashes and under 2,000 vehicle-miles a day. Territories above 3.00 hold under 3% of the vehicle-miles. Group or cap them before any use.
- **Years that look different.** The test covers one year. The traffic is the 2024 level for every year. The 2024 crash file can still be revised.

### Fairness limits of territory variables

- **A territory can stand in for race or income even when neither is in the data.** If busy arterials are not spread evenly over communities, the factors will not be either. A model that is easy to explain can still have this problem.
- **This repository does not test for it.** It uses no census data on people. To test your own factors, join them to census tables and compare factors and errors across groups, before and after you add each feature.
- **The own-record part deserves the same check.** It carries whatever the road features miss, which can include enforcement and the time an ambulance takes.
- **Rules differ per state.** California, for example, allows at most [twenty categories for claims frequency by garaging location](https://www.law.cornell.edu/regulations/california/10-CCR-2632.5), made by grouping ZIP codes or census tracts. Actuaries in the US also work under the standards on [risk classification](https://www.actuarialstandardsboard.org/asops/risk-classification-practice-areas/) and [credibility](https://www.actuarialstandardsboard.org/asops/credibility-procedures/).

## Which features are missing?

AADT, the public traffic count, has no hours and no speeds. Night driving, speeding and congestion need hourly data per road. That can come from telematics or a commercial source such as [TomTom Traffic Stats](https://docs.tomtom.com/traffic-stats/documentation/product-information/introduction?utm_source=github&utm_medium=referral&utm_content=explainable-territory-rating). TomTom's notebooks for its free samples on Databricks are in [tomtom-data-examples](https://github.com/tomtom-international/tomtom-data-examples). Add a column per territory and pass its name: `tr.fit_glm(table, [*tr.FEATURES, 'night_share'])`.

This repository contains no TomTom data.

## Run the tests and the example

```bash
pytest
python scripts/los_angeles.py
```

The script downloads about 170 MB on the first run and rebuilds every table in `results/`.

The code is under the Apache License 2.0. The data is US government data (see [DATA_LICENSE.md](DATA_LICENSE.md)).

## Function reference

| Name | What it does |
|:--|:--|
| `explain_glm` | Multiplier per feature: exp(coefficient * (value - average value)), averages weighted by exposure. |
| `factor_table` | The finished GLM factor per territory, relative to the overall rate, with everything that went into it. |
| `explain_boosted` | The same table for the boosted model, from exact Shapley values on the log rate. |
| `fit_glm` | Poisson GLM with a log link and log exposure as the offset. |
| `predict_glm` | Expected crash rate per territory from the GLM. |
| `fit_boosted` | Gradient boosted trees with Poisson loss. |
| `predict_boosted` | Expected crash rate per territory from the boosted model. |
| `add_credibility` | Mix each territory's own record with the rate a model expects for it (Buhlmann-Straub on actual over expected). |
| `poisson_deviance` | Poisson deviance per territory, to compare models. Lower is better. |
| `load_hpms` | Road sections with AADT for one county, from FHWA's public HPMS service. |
| `load_fars` | Fatal crashes from NHTSA's Fatality Analysis Reporting System, one row per crash. |
| `territory_features` | One row per territory, with a neutral label and features weighted by vehicle-miles. |
| `add_crashes` | Add crashes (a count) and exposure (hundred million vehicle-miles over the given number of years). |

## Documentation and related resources

- [statsmodels: generalized linear models](https://www.statsmodels.org/stable/glm.html)
- [HPMS, federal road volumes and how they are collected](https://www.fhwa.dot.gov/policyinformation/hpms.cfm)
- [FARS, the federal record of fatal crashes](https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars)
- [TomTom example notebooks for insurance](https://github.com/tomtom-international/tomtom-data-examples/tree/main/use-cases/insurance)
- [TomTom Traffic Stats documentation](https://docs.tomtom.com/traffic-stats/documentation/product-information/introduction?utm_source=github&utm_medium=referral&utm_content=explainable-territory-rating)
- [awesome-traffic-data: where to get traffic, crash and flow data](https://github.com/lovedata1983-hash/awesome-traffic-data)
