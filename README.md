# Facial Action Unit Analysis Across Four Toolkits

**SASE-FE discovery study · FRE replication study**

Supplementary results for **Beyond the Duchenne Smile: Action Unit Differences Between Genuine and Posed Expressions Across Six Emotions and Four Toolkits**.

The study compares OpenFace 2.2, OpenFace 3.0, Py-Feat 2.1.5 and LibreFace 0.2.0. Use the workbooks to explore findings, the CSVs for full-precision values and the [statistical scripts](#scripts) to inspect calculations. The [progression and synchronization outputs](#dynamics) cover a separate analysis.

## Start here

Choose the workbook that matches your research question. All links are relative to this README.

| I want to… | Open this workbook |
| --- | --- |
| Explore SASE-FE genuine–posed results and toolkit agreement | [Combined_GvP_and_Toolkit_Results.xlsx](SASE-FE%20Dataset/Statistics/Combined_GvP_and_Toolkit_Results.xlsx) |
| Explore SASE-FE AU–emotion associations | [AU_Emotion_Correlations.xlsx](SASE-FE%20Dataset/Statistics/Emotion%20Associations/AU_Emotion_Correlations.xlsx) |
| Explore FRE replication results | [Combined_Results.xlsx](FRE%20Dataset/Statistics/Combined_Results.xlsx) |
| Compare discovery and replication | [SASE-FE_vs_FRE_Comparison.xlsx](Comparison/SASE-FE_vs_FRE_Comparison.xlsx) |

## Navigate by research question

| Question | Analysis | What it tells you |
| --- | --- | --- |
| Which AUs are associated with an emotion? | [A · Emotion associations](#emotion-associations) | Target emotion versus other emotions within one condition |
| Do genuine and posed sequences differ? | [B · Genuine vs. posed](#genuine-vs-posed) | Paired, within-participant condition effects |
| Do the four toolkits reach similar conclusions? | [C · Toolkit agreement](#toolkit-agreement) | Agreement and differences between toolkit effects |
| Do findings replicate across datasets? | [Cross-dataset comparison](#cross-dataset-comparison) | Descriptive comparison across five shared emotions |

```mermaid
flowchart TD
    A[Supplied image frames] --> B[Four AU extraction toolkits]
    B --> C[Valid-frame sequence summaries]
    C --> D[Emotion associations]
    C --> E[Genuine vs. posed]
    E --> F[Toolkit agreement]
    D --> G[Cross-dataset comparison]
    E --> G
```

## Contents

1. [Folder structure](#folder-structure)
2. [Datasets and analysis cohorts](#datasets)
3. [Toolkit extractions](#toolkit-extractions)
4. [A · Emotion associations](#emotion-associations)
5. [B · Genuine vs. posed](#genuine-vs-posed)
6. [C · Toolkit agreement](#toolkit-agreement)
7. [Combined dataset workbooks](#combined-workbooks)
8. [Cross-dataset comparison](#cross-dataset-comparison)
9. [Statistical settings and column guide](#statistical-settings)
10. [Interpretation and supporting material](#interpretation)
11. [Statistical scripts and tests](#scripts)
12. [Additional progression and synchronization analyses](#dynamics)

## At a glance

| | SASE-FE | FRE |
| --- | --- | --- |
| Role | Discovery | Replication |
| Extracted participants | 50 | 37 |
| Main balanced cohort | 49 | 37 |
| Sequences | 600 | 444 |
| Supplied images | 220,245 | 38,172 |
| Shared emotions | Happy, Sad, Anger, Disgust, Surprise | Happy, Sad, Anger, Disgust, Surprise |
| Dataset-specific emotion | Contempt | Fear (exploratory) |

> **Important:** Genuine and posed refer to protocol-defined labels, not verified internal emotional states. FRE images are not an exhaustive extraction of the original video frames. See [dataset limitations](#datasets) and [interpretation](#interpretation).

<a id="folder-structure"></a>

## 1. Folder structure

Open the dataset or analysis folder directly:

| Folder | SASE-FE | FRE |
| --- | --- | --- |
| Toolkit extractions | [Open folder](SASE-FE%20Dataset/Toolkit%20Extractions) | [Open folder](FRE%20Dataset/Toolkit%20Extractions) |
| Statistics | [Open folder](SASE-FE%20Dataset/Statistics) | [Open folder](FRE%20Dataset/Statistics) |
| Emotion associations | [Open folder](SASE-FE%20Dataset/Statistics/Emotion%20Associations) | [Open folder](FRE%20Dataset/Statistics/Emotion_Associations) |
| Genuine vs. posed | [Open folder](SASE-FE%20Dataset/Statistics/Geniune%20vs%20Posed) | [Open folder](FRE%20Dataset/Statistics/Geniune%20vs%20Posed) |
| Toolkit agreement | [Open folder](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement) | [Open folder](FRE%20Dataset/Statistics/Toolkit%20Agreement) |

[Open cross-dataset comparison folder](Comparison)

The folder links preserve the spelling on disk. SASE-FE uses `Emotion Associations/` and FRE uses `Emotion_Associations/`. Both datasets use `Geniune vs Posed/` and `Toolkit Agreement/`.

Each dataset also has a dated folder described in [section 12](#dynamics). [Scripts](Scripts) contains the primary analysis code and tests. The hidden `.github/modernize/` directory contains development hooks and telemetry helpers unrelated to the research.

[Back to contents](#contents)

---

<a id="datasets"></a>

## 2. Datasets and analysis cohorts

### SASE-FE

We used the SASE-FE dataset introduced by Kulkarni et al. for the discovery study. Please cite the original publication when using SASE-FE or results derived from it.

> K. Kulkarni, C. A. Corneanu, I. Ofodile, S. Escalera, X. Baró, S. Hyniewska, J. Allik, and G. Anbarjafari, “[Automatic Recognition of Facial Displays of Unfelt Emotions](https://doi.org/10.1109/TAFFC.2018.2874996),” *IEEE Transactions on Affective Computing*, vol. 12, no. 2, pp. 377–390, 2021.

Extraction: 50 participants, 600 sequences, 220,245 supplied image frames.
Main balanced statistical cohort: 49 participants; participant 33 excluded
because the posed-contempt sequence failed the valid-frame coverage rule.
Emotions: Happy, Sad, Anger, Disgust, Surprise, Contempt.
One genuine and one posed observation per emotion and participant.
Original videos are unavailable; original recording times cannot be inferred.

### FRE

Extraction and balanced statistical cohort: 37 participants, 444 sequences,
38,172 supplied JPG frames. All 37 participants met whole-sequence eligibility.
Emotions: Happy, Sad, Anger, Disgust, Surprise, Fear.
One genuine and one posed observation per emotion and participant.
Input aliases were normalized for analysis: Angry/Anger -> anger;
Surprised/Surprise -> surprise; Scary (1)/Scary (2)/Fear -> fear.
Original source-folder spellings are preserved in the extraction directories.

**IMPORTANT FRE FRAME LIMITATION:**
The analyses use 38,172 supplied images. Headers of the 444 original videos report 379,705 frames. These images
therefore do not represent exhaustive native-frame extraction. Exact image
indices/timestamps within the original videos are unverified. No missing
timestamps, window durations or variable-frame-rate classifications were
invented. Earlier references to 38,172 FRE frames mean supplied images.

Only five emotions are shared: Happy, Sad, Anger, Disgust, Surprise. Fear results
are exploratory and have no SASE-FE confirmatory counterpart. Contempt occurs
only in SASE-FE. Match statistical procedures, not raw participant counts or
the identity of the sixth emotion.

[Back to contents](#contents)

---

<a id="toolkit-extractions"></a>

## 3. Toolkit extractions

| Toolkit | Occurrence outputs | Native intensity outputs |
| --- | ---: | ---: |
| OpenFace 2.2 | 18 | 17 |
| OpenFace 3.0 | 8 | — |
| Py-Feat | 20 | — |
| LibreFace | 12 | 12 |

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Each toolkit retains the source sequence hierarchy, with one aus.csv per
sequence. There are 600 aus.csv files per toolkit for SASE-FE and 444 per toolkit
for FRE. Typical paths:
`SASE-FE Dataset\Toolkit Extractions\openface_2.2\1\N2H\aus.csv`
`FRE Dataset\Toolkit Extractions\openface_2.2\1\real\Happy\aus.csv`

**Configurations and native AU outputs:**
OpenFace 2.2: FeatureExtraction, separately per sequence, -au_static;
18 native binary occurrence AUs and 17 native intensity AUs (nominal 0-5).
OpenFace 3.0: openface-test 0.1.26, MTL_backbone checkpoint;
8 AU scores in demo order AU01,02,04,06,09,12,25,26. Analysis threshold .50.
These are normalized cosine-similarity scores, not sigmoid probabilities.
The historical *_prob column names do not change their score type.
Py-Feat: version 2.1.5, Detectorv1, au_model="xgb";
20 occurrence outputs, threshold .50 in analysis. Most are uncalibrated
classifier probabilities; AU07, AU11 and AU20 are hard binary outputs.
These results do not use Detectorv2 or native AU intensity predictions.
LibreFace: Python package 0.2.0, MediaPipe alignment and joint AU model;
12 native binary occurrence AUs and 12 native intensity AUs (nominal 0-5).

**`aus.csv`** contains frame-level measurements, not statistical tests. Frame metadata
include image_filename, source_relative_path, frame_index and success. Native AU
column names vary by toolkit (e.g. AU12_c/AU12_r, AU12_prob, AU12, au_12).
Frame indices are supplied-image order, not proof of native-video timing.

Failed detections or missing AU predictions remain in their original row
positions. A failed frame does not mean an AU is absent. Use the recorded valid
frame rules; do not convert missing values to zero. Some unsuccessful OpenFace
rows can contain native numeric placeholders: those are not valid AU readings.

Supporting files can include aus.complete.json completion records, native.csv,
native.log and native_of_details.txt for OpenFace 2.2, and toolkit status/log/PID
files. Native files are intermediate extraction outputs. Status and PID files
are historical records; their presence does not prove a job is currently running.

</details>

[Back to contents](#contents)

---

<a id="emotion-associations"></a>

## 4. A · Emotion associations

### Direct file links

| Result file | SASE-FE | FRE |
| --- | --- | --- |
| `All_Correlations.csv` | [CSV](SASE-FE%20Dataset/Statistics/Emotion%20Associations/All_Correlations.csv) | [CSV](FRE%20Dataset/Statistics/Emotion_Associations/All_Correlations.csv) |
| `Emotion_Friedman_Tests.csv` | [CSV](SASE-FE%20Dataset/Statistics/Emotion%20Associations/Emotion_Friedman_Tests.csv) | [CSV](FRE%20Dataset/Statistics/Emotion_Associations/Emotion_Friedman_Tests.csv) |
| `Emotion_Wilcoxon_Posthoc.csv` | [CSV](SASE-FE%20Dataset/Statistics/Emotion%20Associations/Emotion_Wilcoxon_Posthoc.csv) | [CSV](FRE%20Dataset/Statistics/Emotion_Associations/Emotion_Wilcoxon_Posthoc.csv) |
| `SharedEmotions_Correlations.csv` | [CSV](SASE-FE%20Dataset/Statistics/Emotion%20Associations/SharedEmotions_Correlations.csv) | [CSV](FRE%20Dataset/Statistics/Emotion_Associations/SharedEmotions_Correlations.csv) |

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Question: Which emotions are associated with each AU, separately within genuine
and posed conditions? These tests do NOT directly compare genuine versus posed.

**`All_Correlations.csv`** (1,044 rows per dataset)
Point-biserial correlations of an AU measurement with a target-emotion
indicator (target versus the other five emotions within the same condition).
Positive point_biserial_r means higher AU measurements for the target emotion.
Includes target/reference means, participant counts, permutation p-values,
BH-FDR q-values and 95% participant-bootstrap CIs for the correlation.

**`Emotion_Friedman_Tests.csv`** (174 rows)
Overall within-participant comparison across six emotions, separately by
toolkit, AU, measurement and genuine/posed condition. Reports tie-corrected
Friedman chi-square, Kendall's W, permutation p and BH q.

**`Emotion_Wilcoxon_Posthoc.csv`** (2,610 rows)
All 15 emotion pairs within each condition, toolkit and measurement.
Mean difference and rank-biserial effect use emotion B minus emotion A.
interpret_after_omnibus requires both pairwise q < .05 and omnibus q < .05.

**`SharedEmotions_Correlations.csv`** (870 rows)
Sensitivity analysis restricted to the five shared emotions: each target
versus the other FOUR, making the reference emotion set comparable between
datasets. Do not confuse it with the six-emotion correlation analysis.

**`*_Correlation_Results.xlsx`**
One workbook per toolkit. Separate Posed/Genuine occurrence sheets, with
Posed/Genuine intensity sheets only for OpenFace 2.2 and LibreFace.
OpenFace 3.0 and Py-Feat therefore have two sheets, the others four.
SASE-FE additionally has AU_Emotion_Correlations.xlsx, a combined workbook,
and Methods.txt with the original method description.

</details>

[Back to contents](#contents)

---

<a id="genuine-vs-posed"></a>

## 5. B · Genuine vs. posed

### Direct file links

| Result file | SASE-FE | FRE |
| --- | --- | --- |
| `GvP_Wilcoxon_whole.csv` | [CSV](SASE-FE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_whole.csv) | [CSV](FRE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_whole.csv) |
| `GvP_Wilcoxon_final_half.csv` | [CSV](SASE-FE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_final_half.csv) | [CSV](FRE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_final_half.csv) |
| `GvP_Wilcoxon_final_third.csv` | [CSV](SASE-FE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_final_third.csv) | [CSV](FRE%20Dataset/Statistics/Geniune%20vs%20Posed/GvP_Wilcoxon_final_third.csv) |
| `Window_Robustness.csv` | [CSV](SASE-FE%20Dataset/Statistics/Geniune%20vs%20Posed/Window_Robustness.csv) | [CSV](FRE%20Dataset/Statistics/Geniune%20vs%20Posed/Window_Robustness.csv) |

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Question: For an AU and emotion, do the two protocol-defined conditions differ?
Per participant, D = genuine - posed:
Positive D/effect: higher measurements in sequences labelled genuine.
Negative D/effect: higher measurements in sequences labelled posed.

**`GvP_Wilcoxon_whole.csv`** (522 rows per dataset)
**`GvP_Wilcoxon_final_half.csv`** (522 rows)
**`GvP_Wilcoxon_final_third.csv`** (522 rows)
Paired Wilcoxon signed-rank tests and separate mean-D sign-flip sensitivity
tests for every native AU, emotion, toolkit and supported measurement.
Includes n_pairs, n_nonzero_pairs, condition means, mean/median D, mean-D
bootstrap CIs, W, rank_biserial_r, permutation_p, BH_q, mean_permutation_p,
mean_BH_q, status, conclusion and opening_expression_flag.
W is the smaller rank sum; nonzero differences use average ranks for ties.
The mean-D CI is NOT a CI for rank-biserial r.

Windows count all supplied frames, including failed ones. The final half starts
at zero-based floor(N/2); final third at floor(2N/3). Validity and eligibility are
recalculated within each window. These are frame-position windows, not measured
durations. Some late-window tests can have fewer eligible participant pairs.

**`Window_Robustness.csv`** (522 rows)
Contains both robustness_original and robustness_corrected.
The original rule gives reversal precedence for an opposite late-window sign,
regardless of its significance. The corrected rule calls it Reversed only
when the opposite late effect has q < .05. Otherwise it is labelled
"Sign change, not significant". Other labels distinguish robust, attenuated,
late-only and no significant findings. Examine the window-specific q-values.

**`*_GvP_Results.xlsx`**
Per-toolkit results split by measurement and window. There are six sheets for
each native-intensity toolkit and three for occurrence-only toolkits.

"Real > Fake" / "Fake > Real" are shorthand for the protocol labels with
Wilcoxon BH q < .05. "No difference" means no statistically detected difference,
not equivalence. Untestable all-zero/missing contrasts keep missing p/q and an
explicit status; planned BH denominators retain those hypothesis slots.

opening_expression_flag describes a possible initial-expression confound.
SASE-FE posed sequences start with another emotion in the protocol. FRE's local
documentation describes neutral starts in both conditions, so FRE flags are
false under that documented protocol; this was not visually verified per video.

</details>

[Back to contents](#contents)

---

<a id="toolkit-agreement"></a>

## 6. C · Toolkit agreement

### Direct file links

| Result file | SASE-FE | FRE |
| --- | --- | --- |
| `Toolkit_Agreement_Table.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Agreement_Table.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Agreement_Table.csv) |
| `Toolkit_Friedman.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Friedman.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Friedman.csv) |
| `Toolkit_Pairwise_Wilcoxon.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Pairwise_Wilcoxon.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Pairwise_Wilcoxon.csv) |
| `Toolkit_Pairwise_Mean_Test_FDR.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Pairwise_Mean_Test_FDR.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Pairwise_Mean_Test_FDR.csv) |
| `Toolkit_Intensity_Effect_Comparison.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Intensity_Effect_Comparison.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Intensity_Effect_Comparison.csv) |
| `Toolkit_Agreement_Statistics.csv` | [CSV](SASE-FE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Agreement_Statistics.csv) | [CSV](FRE%20Dataset/Statistics/Toolkit%20Agreement/Toolkit_Agreement_Statistics.csv) |

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Question: Do toolkits give similar conclusions/effects within the same dataset?
These are BETWEEN-TOOLKIT comparisons, not between-dataset significance tests.
Results cover whole-sequence and final-half windows.

**`Toolkit_Agreement_Table.csv`** (456 rows)
Conclusions for each measuring toolkit by AU, emotion, measure and window;
n_toolkits_measuring/testable; consensus and opening-expression flag.
States include Real > Fake, Fake > Real, No difference, Untestable and
Not measured. Majority means strictly more than half of measuring toolkits.

**`Toolkit_Friedman.csv`** (168 rows: 84 per window)
Occurrence-only comparison of participant D values across at least three
toolkits. Includes complete-participant counts, number of toolkits,
tie-corrected statistic, Kendall W, permutation p, chi-square p and BH q.

**`Toolkit_Pairwise_Wilcoxon.csv`** (732 rows: 366 per window)
Occurrence toolkit pairs: delta-D = D_toolkitA - D_toolkitB. Paired effects
and tests compare the genuine-minus-posed effects, not raw frame scores.
supported requires pairwise q < .05 AND Friedman q < .05.
AUs measured by exactly two toolkits receive a separately marked direct
test without a Friedman gate. They are not gated post-hoc findings.

**`Toolkit_Pairwise_Mean_Test_FDR.csv`** (732 rows)
Separate BH results for mean-sign-flip toolkit comparisons. In the SASE-FE
results this appendix supplies mean-test q-values absent from the main
pairwise table. Do not use Wilcoxon q-values for the mean test.

**`Toolkit_Intensity_Effect_Comparison.csv`** (144 rows: 72 per window)
OpenFace 2.2 versus LibreFace on 12 shared intensity AUs. Compares signed
rank-biserial effects, delta-r = OF2 r - LibreFace r, with aligned participant
bootstrap CIs. Native intensity scales may be differently calibrated, so
these are standardized-effect comparisons rather than raw-score comparisons.

**`Toolkit_Agreement_Statistics.csv`** (20 summary rows)
Pairwise Cohen kappa on conclusions, Spearman correlations of signed effects,
all-four Fleiss kappa for common occurrence AUs, and percentage unanimity for
combinations measured by at least two toolkits. Undefined values stay missing.
When every conclusion is the same category, kappa can be undefined even
with high agreement. Agreement on "No difference" does not prove equivalence.

</details>

[Back to contents](#contents)

---

<a id="combined-workbooks"></a>

## 7. Combined dataset workbooks

- [Combined_GvP_and_Toolkit_Results.xlsx](SASE-FE%20Dataset/Statistics/Combined_GvP_and_Toolkit_Results.xlsx)
- [Combined_Results.xlsx](FRE%20Dataset/Statistics/Combined_Results.xlsx)

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

`SASE-FE Dataset\Statistics\Combined_GvP_and_Toolkit_Results.xlsx`
README, Test_Summary, Whole, Final_Half, Final_Third, Robustness, Conclusions,
Friedman, Pairwise, Intensity_Effects, Agreement_Statistics, Verification.
AU-emotion results are in the separate `AU_Emotion_Correlations.xlsx` workbook.

`FRE Dataset\Statistics\Combined_Results.xlsx`
README, Families, Whole, Final_Half, Final_Third, Robustness, Conclusions,
Friedman, Pairwise, Intensity_Effects, Agreement_Statistics, Verification,
Confirmatory, Emotion_Correlations, Emotion_Friedman, Emotion_Wilcoxon.

FRE's Confirmatory sheet is an ADDITIONAL replication-only analysis. Prespecified
happiness hypotheses: genuine > posed occurrence for AU06,07,10,12,14 in measuring
toolkits, plus genuine > posed intensity for AU06/AU12 in OF2/LibreFace. There
are 21 tests per window (whole/final half), with separate confirmatory BH.
Fear is excluded. This has no matching confirmatory discovery family in SASE-FE.

</details>

[Back to contents](#contents)

---

<a id="cross-dataset-comparison"></a>

## 8. Cross-dataset comparison

Start with [SASE-FE_vs_FRE_Comparison.xlsx](Comparison/SASE-FE_vs_FRE_Comparison.xlsx) for matched results.

[Cross_Dataset_Agreement_by_Emotion.xlsx](Comparison/Cross_Dataset_Agreement_by_Emotion.xlsx) is an **exploratory shortlist**. Its five emotion sheets select matching effect directions with absolute rank-biserial effects of at least 0.20 in both datasets and unadjusted p < .10 in at least one. These criteria were chosen after reviewing the results. Inclusion alone does not establish FDR significance or confirmatory replication.

### Direct file links

- [SASE-FE_vs_FRE_Shared_Emotion_Effects.csv](Comparison/SASE-FE_vs_FRE_Shared_Emotion_Effects.csv)
- [SharedEmotions_Correlations_SASE-FE.csv](Comparison/SharedEmotions_Correlations_SASE-FE.csv)
- [SharedEmotions_Correlations_FRE.csv](Comparison/SharedEmotions_Correlations_FRE.csv)

**`SASE-FE_vs_FRE_Comparison.xlsx`** has four sheets:
Shared_Emotion_GvP: whole/final-half condition effects for the five shared
emotions, matched by toolkit, measurement, emotion and AU. Contains signed
rank-biserial effects, directions, conclusions, n_pairs and same_direction.
Contempt_SASE_FE: the SASE-FE-only emotion, kept separate.
Fear_FRE: the FRE-only emotion, kept separate and exploratory.
Shared_Correlations: five-emotion correlation sensitivity results side by side.

**`SASE-FE_vs_FRE_Shared_Emotion_Effects.csv`**
Machine-readable shared-emotion genuine-versus-posed comparison table.
**`SharedEmotions_Correlations_SASE-FE.csv`**
**`SharedEmotions_Correlations_FRE.csv`**
The corresponding five-emotion correlation results used for comparison.

These comparisons are DESCRIPTIVE comparisons of effect sizes, directions and
conclusions. They do not contain a new inferential test of a dataset-by-condition
interaction. A significant result in one dataset and a nonsignificant result in
the other does not itself establish a statistically significant dataset difference.
Participant counts differ (49 versus 37); do not compare significant-test counts
as though they were tests of dataset differences.

[Back to contents](#contents)

---

<a id="statistical-settings"></a>

## 9. Statistical settings and column guide

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Seed: 20261116. Permutations: 10,000. Participant bootstrap resamples: 2,000.
CIs: percentile 95%. Minimum sequence valid-frame coverage: 80%.
Sequence summaries: valid-frame occurrence proportion or mean native intensity.
Bootstrap resampling preserves observations belonging to a selected person.
Raw frames are not treated as independent participant observations.

p / permutation_p: unadjusted test p-value.
q / BH_q / q_value: Benjamini-Hochberg FDR-adjusted value for its named family.
point_biserial_r: target-emotion association; different from rank_biserial_r.
rank_biserial_r: signed-rank effect; check the file's difference direction.
ci_low/high: check which statistic is named; correlation CIs and mean-D CIs
refer to different quantities. Undefined CIs remain unavailable.
supported: a specified decision rule, sometimes including an omnibus gate.

**Main planned BH families are the same size in both datasets:**
Six-emotion correlations: occurrence 696; intensity 348.
Within-condition emotion Friedman: occurrence 116; intensity 58.
Emotion-pair Wilcoxon: occurrence 1,740; intensity 870.
Five-shared-emotion correlations: occurrence 580; intensity 290.
Genuine-versus-posed: occurrence 348; intensity 174 per window and test type.
Toolkit Friedman: 84 per window.
Toolkit pairwise: 366 per window, separate Wilcoxon and mean-test families.

The inherited emotion-pair function reports all-zero pairs as p=1 with an
undefined rank effect. The genuine-versus-posed function reports such pairs as
untestable with missing exported p/q and planned BH slots retained internally.
This distinction preserves the original SASE-FE functions, rather than silently
changing their treatment during replication.

Both signed-rank and mean sign-flip inference require valid null sign-exchangeability
assumptions; the mean sensitivity test is not assumption-free. Missing values
must not be interpreted as zero effects or nonsignificant p-values.

</details>

[Back to contents](#contents)

---

<a id="interpretation"></a>

## 10. Interpretation and supporting material

<details>
<summary>Expand detailed methods, file descriptions and reading notes</summary>

Genuine and posed labels describe the elicitation protocols. Agreement between tools measures consistency of conclusions. It cannot establish a participant's emotional state or the accuracy of a detector.

To check the genuine fear AU05 intensity finding, open [FRE All_Correlations.csv](FRE%20Dataset/Statistics/Emotion_Associations/All_Correlations.csv). Filter for `openface_2.2`, `AU05`, `fear`, `genuine` and `intensity`. This compares 37 fear sequences with 185 other sequences from the same 37 participants. For a direct comparison of genuine and posed fear, use the [paired tests](#genuine-vs-posed).

The six-emotion analysis forms one row per participant with six columns per condition. Each permutation assigns the target label to one sequence per row. The bootstrap resamples whole participant rows with replacement. If a confidence interval is missing, check `status` and `valid_bootstrap_resamples` for undefined estimates.

</details>

[Back to contents](#contents)

---

<a id="scripts"></a>

## 11. Statistical scripts and tests

For the emotion associations, start with `analyze_features()` in `au_emotion_correlations.py`. It groups the data by toolkit, AU, modality and condition before calling `correlation_inference()`.

| File | Purpose |
| --- | --- |
| [analysis_config.json](Scripts/analysis_config.json) | Study settings, AU lists, thresholds, seed and resampling counts. The FRE driver supplies its own emotion list. |
| [au_data.py](Scripts/au_data.py) | Maps AU columns, checks frame validity and builds features. |
| [revision.py](Scripts/revision.py) | Produces SASE-FE sequence summaries and checks sensitivity to frame windows and thresholds. |
| [au_emotion_correlations.py](Scripts/au_emotion_correlations.py) | Calculates point-biserial correlations, within-participant permutations, bootstrap intervals and emotion comparisons. |
| [au_statistics.py](Scripts/au_statistics.py) | Shared statistical helpers, including seeded random streams and BH adjustment. |
| [au_friedman.py](Scripts/au_friedman.py) | Friedman tests for matched observations and permutation inference. |
| [au_between_toolkits.py](Scripts/au_between_toolkits.py) | Loads saved features and compares effects between toolkits. |
| [genuine_vs_posed.py](Scripts/genuine_vs_posed.py) | Pairs genuine and posed sequences and compares condition effects across toolkits. |
| [fre_replication.py](Scripts/fre_replication.py) | Maps FRE labels, aggregates sequences and applies the shared analyses to FRE. |
| [tests/test_au_emotion_correlations.py](Scripts/tests/test_au_emotion_correlations.py) | Checks correlation and signed-rank calculations and AU mappings. |
| [tests/test_fre_replication.py](Scripts/tests/test_fre_replication.py) | Checks FRE label mappings and corrections. |

**Reproduction limits.** You can inspect the saved results directly. Running the original pipeline requires additional inputs and path changes. Several scripts reference the original local directories. The FRE module reads `Step0_Label_Mapping.csv` at import time, so even its test needs this external file. The pipeline also expects sequence manifests and cached features. `revision.py` imports `intensity_effect_comparison.py`, which is absent from `Scripts/`. Some entry points reuse existing outputs or stop when a completed analysis exists.

[Back to contents](#contents)

<a id="dynamics"></a>

## 12. Additional progression and synchronization analyses

The `D_Progression_Synchronization_2026-11-29` folders divide each sequence into ten segments and examine how AUs change and occur together. For the paper's whole, final-half and final-third comparisons, use [section 5](#genuine-vs-posed).

| File or folder | SASE-FE | FRE |
| --- | --- | --- |
| README.txt | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/README.txt) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/README.txt) |
| Methods.txt | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Methods.txt) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Methods.txt) |
| Comprehensive_Report.docx | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Comprehensive_Report.docx) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Comprehensive_Report.docx) |
| Consolidated_Results.xlsx | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Consolidated_Results.xlsx) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Consolidated_Results.xlsx) |
| Results_By_Emotion_Toolkit.csv | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Results_By_Emotion_Toolkit.csv) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Results_By_Emotion_Toolkit.csv) |
| Global_Trajectory_Tests.csv | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Global_Trajectory_Tests.csv) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Global_Trajectory_Tests.csv) |
| Synchronization_Tests.csv | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Synchronization_Tests.csv) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Synchronization_Tests.csv) |
| Graph_Gallery.html | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Graph_Gallery.html) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Graph_Gallery.html) |
| Synchronization_Graph_Gallery.html | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Synchronization_Graph_Gallery.html) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Synchronization_Graph_Gallery.html) |
| reproducibility | [SASE-FE](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/reproducibility) | [FRE](FRE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/reproducibility) |

Download the HTML galleries with their `Graphs/` and `Synchronization_Graphs/` folders to browse the figures locally. The two figure indexes map charts to output files.

| Files | What to look for |
| --- | --- |
| `AU_Mapping.csv`, `Frame_Window_Quality.csv`, `Trajectory_Eligibility.csv` | AU definitions, valid frames and inclusion decisions. |
| `Participant_Ten_Segment_Measurements.csv.gz`, `Participant_Synchronization_Measurements.csv.gz` | Compressed participant-level measurements. `computed/` contains intermediate tables. |
| `Trajectory_Curves.csv`, `Global_Trajectory_Tests.csv`, `Synchronization_Tests.csv` | Curve values and complete test results, including nonsignificant comparisons. |
| `FDR_Families.csv`, `Significant_*.csv`, `Exploratory_*_Unadjusted_Only.csv` | Correction families, adjusted discoveries and nominal findings. Keep these groups separate. |
| `Configuration.json`, `Software_Versions.json`, `Reused_Functions.json`, `Reuse_Decisions.txt` | Analysis settings, software versions and reused code. |
| `Existing_Statistics_Inventory.csv`, `Source_Frame_Output_Provenance.csv`, `Verification.csv`, `Final_Deliverable_Verification.csv`, `Completion.json`, `status.json` | Input records, validation checks and run status. |

The [additional cross-dataset comparison](SASE-FE%20Dataset/Statistics/D_Progression_Synchronization_2026-11-29/Cross_Dataset_Comparison) is stored under SASE-FE and covers both datasets. Start with `Whole_Study_Summary.txt` or `Both_Datasets_Comparison.xlsx`. The trajectory and synchronization CSVs match effects across datasets. The concordance files compare toolkit conclusions. The report with `With_Exploratory_Findings` in its name also includes unadjusted findings.

[Back to contents](#contents)

