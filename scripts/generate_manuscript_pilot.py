"""Generate long, internally consistent PDF fixtures for manuscript review QA.

All study data and results in these papers are invented. The only real items are
the two referenced graph-learning papers, whose DOIs are included to exercise
the manuscript literature lookup.
"""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf"
OUTPUT.mkdir(parents=True, exist_ok=True)
TITLE = "Citation-Aware Forecasting of Scientific Paper Impact"
NOTICE = "SYNTHETIC TEST PAPER. All study data and results are invented for application testing."
REFERENCES = [
    "Hamilton, W., Ying, R., and Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. arXiv:1706.02216. DOI: 10.48550/arXiv.1706.02216.",
    "Kipf, T. N. and Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR. arXiv:1609.02907. DOI: 10.48550/arXiv.1609.02907.",
]
PAGE_GROUPS = ((0,), (1, 2), (3,), (4,), (5,), (6,), (7, 8))

PAPERS = {
    "manuscript-pilot-a.pdf": {
        "pages": [
            {"heading": "Abstract and motivation", "paragraphs": [
                NOTICE,
                "We ask whether citation-neighborhood messages improve early forecasts of later citation tiers. To make the review workflow reproducible without presenting invented evidence as fact, this test paper uses a fully synthetic corpus. It is designed to exercise checks for a clear question, a time-safe feature cutoff, comparison baselines, uncertainty, limitations, and data transparency.",
                "The corpus contains 1,500 generated work records assigned to five broad fields. Each work has a publication year, title tokens, reference links, and annual citation counts. Records are partitioned by publication year: 900 training papers from 2011-2015, 150 selection papers from 2016, 150 calibration papers from 2017, and 300 test papers from 2020. The unused 2018-2019 years are excluded from this benchmark version and are not silently included in any split.",
                "The target for each record is its lower, middle, or top citation tier within its field and publication-year cohort. Tiers are computed from citations received in years three through five after publication. A paper's features stop at publication year plus two. Therefore, none of the citations counted in its target window can enter its input features.",
            ]},
            {"heading": "Research question and contribution", "paragraphs": [
                "The primary question is: on a later-year test cohort, does adding messages from cited papers and text-similar topic neighbors improve three-class citation-tier classification over a title-only baseline? The estimand is a difference in held-out classification accuracy on the same 300 synthetic test works. This is a controlled software fixture, not a claim about scientific papers in the real world.",
                "The contribution is intentionally narrow. We specify a date-aware graph construction, compare it with a title-only model, report the full test confusion matrices, and describe the uncertainty and coverage limitations. We do not claim that citations measure scientific validity, novelty, acceptance probability, or social value. Citation volume is affected by field size, language, database coverage, and time since publication.",
                "The generated records are not sampled from OpenAlex and contain no human participants, private data, or real author identities. The paper's synthetic notice is repeated in the PDF so the application can distinguish a test fixture from submitted research. The OpenAlex identifiers in the reference list point only to real methodological papers; the reported experiment is fictional.",
            ]},
            {"heading": "Related work and scope", "paragraphs": [
                "GraphSAGE describes an inductive approach for learning representations from node attributes and neighborhood aggregation [1]. A graph convolutional network provides a related message-passing baseline for semi-supervised classification on graph-structured data [2]. These papers motivate the model family, but they do not establish that graph messages improve citation forecasting in this synthetic task.",
                "Our comparison differs from a general graph-classification study because each forecast is tied to a publication-time cutoff. At prediction time, the target's future citing works are unavailable. We therefore include only reference edges to works published before the target and compute neighbor citation summaries from years before the target publication year. A common source of leakage is to build a present-day graph and then evaluate historical predictions; our construction is intended to avoid that error.",
                "The literature comparison is limited to two model-method references. We do not claim a systematic review of citation-impact forecasting, and we do not infer novelty from these records. A real empirical paper would need a broader search strategy, documented screening, and comparisons with established field-normalized impact measures.",
            ]},
            {"heading": "Data and eligibility", "paragraphs": [
                "The fixture generator creates 1,500 unique records using seed 42. It assigns each record one of five broad fields and a year in one of four retained cohorts. Titles are generated from field-specific and shared tokens. Reference edges point only to records from earlier years. Annual citations are generated as nonnegative integer counts, with distributions that differ by field and year to make field-relative tiers meaningful.",
                "A record is eligible if it has a nonempty title, a valid publication year, and at least one observed annual count for the input window. The 2020 test subset contains 300 eligible works. The synthetic inclusion process is known exactly because the generator created every record; there is no real-world missingness or selection mechanism. The results should not be interpreted as an estimate for a bibliographic database.",
                "For each publication-year and field cohort, the lower tier is below the median of five-year citations, the middle tier is at or above the median and below the 90th percentile, and the top tier is at or above the 90th percentile. The test cohort contains 150 lower-tier, 105 middle-tier, and 45 top-tier works. These supports sum to 300 and are fixed before model fitting.",
            ]},
            {"heading": "Feature cutoff and model protocol", "paragraphs": [
                "Input features include title text, the three annual citation bins from publication year through year plus two, reference count, and aggregated messages from eligible earlier cited works and same-topic neighbors. Citation summaries for a neighbor stop before the target's publication year. We exclude venue rank, current author metrics, present-day citations, and any target-window count. The target label is stored separately and is never included in the feature matrix.",
                "The title-only baseline uses the same title representation and classifier head but receives zero graph messages. The GraphSAGE variant adds mean-pooled messages for the reference and topic relations. Both variants use the same training records, class definitions, feature cutoff, and 2020 test set. Hyperparameters are selected on 2016, and probability temperature is calibrated on 2017. The 2020 test set is used once after those choices are frozen.",
                "The purpose of this fixture is also to test whether the manuscript reviewer recognizes reproducible split boundaries and asks about graph coverage. The graph is available for every test record by construction, which is unlike a live corpus where cited works can be absent or DOI matching can fail. A deployed model would need to report coverage alongside accuracy.",
            ]},
            {"heading": "Outcomes and statistical analysis", "paragraphs": [
                "The primary metric is top-1 accuracy. We also report the raw confusion matrices so that class support and every correct prediction can be checked by addition. Macro-F1 and class-specific recall are computed from those same matrices. The majority baseline always predicts the lower tier, which is the largest test class: 150 of 300, or 50.0 percent.",
                "We report Wilson 95 percent intervals for each model's accuracy. These intervals describe binomial uncertainty for each model separately. We do not run a paired significance test for the difference between models, and we do not describe the difference as statistically significant. The absolute difference is a descriptive comparison in this fictional test set.",
                "All outcomes use the same 300 test works and the same class labels. Confusion matrix rows are actual classes in the order lower, middle, top; columns are predicted classes in the same order. Any reviewer can recompute the diagonal, class supports, precision, recall, and accuracy from the results table.",
            ]},
            {"heading": "Results", "paragraphs": [
                "The title-only model is correct on 226 of 300 test works, for 75.3 percent accuracy. GraphSAGE is correct on 242 of 300, for 80.7 percent accuracy. The majority baseline is correct on 150 of 300, for 50.0 percent. The descriptive GraphSAGE minus title-only difference is 16/300, or 5.3 percentage points. No test of statistical significance is reported.",
                "The title-only model recalls 129 of 150 lower-tier works, 70 of 105 middle-tier works, and 27 of 45 top-tier works. GraphSAGE recalls 132 of 150 lower-tier works, 77 of 105 middle-tier works, and 33 of 45 top-tier works. These recall fractions use the actual class support in the row and not the number predicted into a class.",
                "The numerical results are intentionally chosen so that the matrix totals, diagonal counts, class supports, and reported accuracies agree. They are fictional test content. A successful application review should still describe them as author-reported synthetic numbers rather than verified evidence.",
            ], "table": {
                "title": "Table 1. Actual-by-predicted counts; n=300",
                "rows": [
                    ["Actual", "Title: lower", "Title: middle", "Title: top", "Graph: lower", "Graph: middle", "Graph: top"],
                    ["Lower (150)", "129", "21", "0", "132", "18", "0"],
                    ["Middle (105)", "21", "70", "14", "15", "77", "13"],
                    ["Top (45)", "0", "18", "27", "0", "12", "33"],
                    ["Correct / n", "226 / 300", "", "75.3%", "242 / 300", "", "80.7%"],
                ],
            }},
            {"heading": "Interpretation and limitations", "paragraphs": [
                "Within this generated cohort, the GraphSAGE confusion matrix has 16 more correct test classifications than the title-only matrix. This result demonstrates that the fixture contains a measurable distinction for an application to summarize. It does not demonstrate that the GNN is better for real papers; the synthetic generator creates the data and the graph patterns being tested.",
                "The 2020 cohort contains only 300 works and has 45 top-tier works. Even a correct top-tier prediction rate can change substantially under a different generator or field mix. The task has only three coarse classes, and the majority baseline is not a useful scientific-quality threshold. An accuracy score can hide class-specific failures, which is why we include the full matrix and recall by class.",
                "The simulated graph has perfect identifiers and no missing citations, retractions, language effects, or cross-database matching errors. Real citation networks are incomplete and change over time. We do not measure calibration error, robustness across disciplines, sensitivity to missing edges, or performance under distribution shift. Those are required before applying any result to researchers or funding decisions.",
            ]},
            {"heading": "Reproducibility, ethics, and references", "paragraphs": [
                "The fixture specification, generator seed, split sizes, class supports, and confusion matrices are stated in this paper and in the separate answer key. There are no real people, private records, or human-subject procedures. The application should report that the paper is synthetic and should not interpret the example as a real study or as ground truth for citation forecasting.",
                "A real follow-up would pre-register the temporal evaluation, freeze each paper's input snapshot at a declared date, compare against a field-year baseline, publish the eligible-paper manifest, and quantify graph coverage. Two independent reviewers would assess manuscript-level findings; an ML evaluation would remain a separate analysis with mature outcomes.",
                "References",
                *REFERENCES,
            ]},
        ],
    },
    "manuscript-pilot-b.pdf": {
        "pages": [
            {"heading": "Abstract and motivation", "paragraphs": [
                NOTICE,
                "This study examines whether citation graphs improve forecasts of later paper impact. We created a synthetic collection of 600 records and compared a title-based model with a graph neural network. A random 70/30 split produced 72.8 percent accuracy for the title model and 78.3 percent for the graph model on the test subset. The results look promising, but the data snapshot date, field-specific thresholds, duplicate handling, and exact feature cutoff were not documented before analysis.",
                "The corpus contains 420 training and 180 test records. The test records include 90 lower-tier, 63 middle-tier, and 27 top-tier papers. Five-year citations are intended to define the outcome, but the manuscript does not state whether citation counts were taken from publication years three through five or from a current lifetime total. The reported figures are internally consistent with the results table, but the evaluation design leaves open important leakage questions.",
                "The goal is exploratory model comparison, not a claim that citation counts measure scientific quality or acceptance. Because the train/test split is random across years, papers from the same year and field may appear in both sets. The apparent improvement could reflect temporal overlap or differences in metadata coverage rather than a useful graph signal.",
            ]},
            {"heading": "Research question and contribution", "paragraphs": [
                "The research question is whether a graph neural network classifies citation-impact tiers more accurately than a title-only baseline. The target has three categories: lower, middle, and top. We compare the two models on one held-out subset and report the total number of correct predictions. The paper does not preregister the comparison or specify a minimum practically important difference.",
                "The contribution is a small benchmark comparison in a generated dataset. This can be useful for testing an analysis pipeline, but it cannot answer whether citation neighborhoods help on actual scholarly records. We do not provide a theoretical result or a calibrated estimate of future citations. We also do not assess whether the feature set transfers to fields with different citation practices.",
                "The analysis is intentionally an intermediate-quality example. It includes a research question, a dataset size, a baseline, model names, and a result table. It omits information that a professor would need to reproduce the experiment, especially the date of the citation snapshot and the rule that separates predictors from the target window.",
            ]},
            {"heading": "Related work and prior methods", "paragraphs": [
                "GraphSAGE provides an inductive method that aggregates information from node features and sampled neighborhoods [1]. Graph convolutional networks offer another message-passing approach for node classification [2]. Both are relevant methodological references for a citation graph experiment, but neither paper directly validates our target definition or data split.",
                "Our work applies these model families to a three-class citation outcome. The title model is a reasonable starting point because titles are available for most records. The graph model adds information from citation links. We do not define whether the links are references made by the target, later works that cite the target, or both. That distinction matters because edges created after the target's publication can reveal future information.",
                "The search for prior work was informal. We selected two well-known graph-learning papers and did not search databases systematically. We have not compared against a field-normalized citation percentile, a year-only baseline, or a model using early citation counts without graph structure. Therefore the observed difference cannot be attributed specifically to graph messages.",
            ]},
            {"heading": "Data and sampling", "paragraphs": [
                "We generated 600 synthetic work records with a title, a field, a publication year, reference links, and a citation count. Records were randomly shuffled and split into 420 training rows and 180 test rows using a 70/30 ratio. We do not state the random seed, whether the split was stratified by field or tier, or how duplicated and near-duplicated titles were handled.",
                "The test labels contain 90 lower-tier, 63 middle-tier, and 27 top-tier works. These counts total 180. The lower tier is the largest class, so a classifier that always predicts lower would be correct on 90/180, or 50.0 percent. We do not report the field composition of the test records, even though citation rates differ by field.",
                "All records are synthetic and were generated for this fixture. The methods do not describe the generator, the citation-count distribution, or the missing-data process. There is no external dataset, and we do not claim the records represent OpenAlex or any scholarly corpus. A production study would need to document these details and include a separately sampled external test cohort.",
            ]},
            {"heading": "Feature and training procedure", "paragraphs": [
                "The title-only model converts title words to numeric features and fits a classifier. The graph model combines the title representation with mean messages from linked works. The paper does not specify the text vocabulary, graph aggregation depth, hidden dimension, optimization procedure, model selection rule, or calibration method. It is also unclear whether missing references are treated as an empty graph or removed from analysis.",
                "Citation features were collected from a metadata export on one date, but that date is not reported. We do not state whether each input feature stops at publication year plus two or whether current counts are included. If citations received after the prediction cutoff enter the feature set, the model can see part of the future target. The random split does not protect against this temporal leakage.",
                "The same test set is used to compare model accuracy. We do not describe a validation set or an untouched final test. If architecture and thresholds were adjusted after seeing the test score, the reported result would be optimistic. This omission is a limitation of the study, not proof that leakage occurred in the generated data.",
            ]},
            {"heading": "Outcome and analysis", "paragraphs": [
                "The primary measure is classification accuracy, defined as correct test labels divided by 180 test works. We report no confidence interval, paired comparison, or significance test. The graph score exceeds the title score by 10/180, or 5.6 percentage points. This arithmetic difference is descriptive; we cannot conclude that it is statistically significant or that it will generalize.",
                "The results table uses actual classes in rows and predicted classes in columns. The title model is correct on 71 lower, 41 middle, and 19 top examples, for 131/180 or 72.8 percent. The graph model is correct on 75 lower, 45 middle, and 21 top examples, for 141/180 or 78.3 percent. The supports match the stated test class counts.",
                "A stronger evaluation would report per-class precision and recall, macro-F1, calibrated probabilities, and uncertainty intervals. It would use temporal splitting, freeze features at the forecast cutoff, deduplicate across partitions, and compare a graph model against a non-graph early-citation baseline. None of those additional metrics are available in this fixture.",
            ]},
            {"heading": "Results", "paragraphs": [
                "The title model reaches 72.8 percent accuracy, and the graph model reaches 78.3 percent on the 180-row random test subset. The majority baseline is 50.0 percent. These results are based on the fixed matrices below: the model totals, row supports, and accuracy calculations agree. No confidence interval or paired statistical test was conducted.",
                "The graph model correctly classifies four more lower-tier works, four more middle-tier works, and two more top-tier works than the title model. This count comparison is descriptive only. It does not reveal which individual examples changed class, and the experiment did not test whether graph messages caused the difference.",
                "Because the split is random and metadata cutoff is unspecified, this result should be treated as preliminary. The figure cannot support a statement that a paper has a 78 percent chance of success. It is only a retrospective accuracy value on a synthetic set with three citation classes.",
            ], "table": {
                "title": "Table 1. Actual-by-predicted counts; n=180",
                "rows": [
                    ["Actual", "Title: lower", "Title: middle", "Title: top", "Graph: lower", "Graph: middle", "Graph: top"],
                    ["Lower (90)", "71", "19", "0", "75", "15", "0"],
                    ["Middle (63)", "16", "41", "6", "13", "45", "5"],
                    ["Top (27)", "1", "7", "19", "1", "5", "21"],
                    ["Correct / n", "131 / 180", "", "72.8%", "141 / 180", "", "78.3%"],
                ],
            }},
            {"heading": "Discussion and limitations", "paragraphs": [
                "The graph model's accuracy is ten cases higher than the title model's accuracy in this synthetic test. This observation motivates a better-controlled experiment, but the model comparison is confounded by an undocumented feature cutoff, random partitioning, and incomplete training details. The authors should not describe the graph model as superior without a temporal holdout and paired uncertainty analysis.",
                "The sample is small and generated. It has only 27 top-tier test examples, so top-tier estimates are especially uncertain. We do not report whether generated records resemble real papers, whether field groups are balanced, or how citation counts were sampled. The five-year target is under-specified, and the use of a current metadata export may mix information from different dates.",
                "The manuscript has no code or data dictionary. A replication would require the generator, raw split manifest, exact feature definitions, model hyperparameters, and criteria for excluding missing records. The two references support the model family but do not establish the validity of our design. We therefore treat this study as exploratory and make no claims about peer review or scientific quality.",
            ]},
            {"heading": "Conclusion and references", "paragraphs": [
                "In a 180-record random test subset, the graph model has 78.3 percent accuracy and the title model has 72.8 percent. The counts are internally consistent, but the random split and undocumented citation cutoff prevent a strong temporal interpretation. The next experiment should freeze inputs at a declared date, use a later-year test cohort, report field-level support, and retain a test set untouched by model selection.",
                "This paper is deliberately a mixed-quality fixture. Its question and arithmetic are clear enough to follow, but its design leaves unresolved whether the apparent gain reflects valid early evidence. Review findings should distinguish observed manuscript omissions from assumptions about what the authors did.",
                "References",
                *REFERENCES,
            ]},
        ],
    },
    "manuscript-pilot-c.pdf": {
        "pages": [
            {"heading": "Abstract and motivation", "paragraphs": [
                NOTICE,
                "We test whether a citation graph predicts the future success of papers. We selected 60 synthetic records that were easy to inspect and randomly assigned 42 to training and 18 to testing. The title-only model was correct on 11 of 18 test records, which is 61.1 percent accuracy. The graph model was correct on 12 of 18, or 66.7 percent. The majority baseline is 10 of 18, or 55.6 percent. The table totals agree with these numbers, but the design does not support a reliable prediction claim.",
                "We define success as top citation impact, but do not specify the field, cohort, or exact citation threshold. The feature set includes current lifetime citations through 2025, while the target is described as citations received in 2021-2025. The same period therefore appears in both input and target. The methods also state that we adjusted the decision threshold after reviewing the 18 test cases and report performance on those same cases.",
                "The purpose of this low-quality fixture is to test whether an application flags target leakage, a tiny convenience sample, reused test data, and claims broader than the evidence. The arithmetic is internally consistent so a review does not need to rely on simple table errors to identify the more important methodological weaknesses.",
            ]},
            {"heading": "Research question and claims", "paragraphs": [
                "The question is whether a graph model can predict paper success. We use the word success to mean a citation tier, but do not define whether the tier is based on lifetime citations, a fixed window, or a field-normalized percentile. The abstract calls the task future prediction even though the paper does not freeze the input features before the outcome period.",
                "The paper claims that the graph model is ready to guide researcher decisions because it exceeds a majority baseline on this sample. This statement is stronger than the evidence. Eleven correct predictions out of eighteen have substantial sampling uncertainty, and the test set was used to select a threshold. The comparison cannot establish generalization to new years, fields, or research questions.",
                "The manuscript includes a research question, a numeric outcome, and a results table. It does not state a falsifiable hypothesis about when graph messages should help, why the selected records represent the target population, or how a user should interpret a predicted probability. The term success should be replaced with the exact measured outcome throughout.",
            ]},
            {"heading": "Related work and prior work", "paragraphs": [
                "GraphSAGE aggregates node features from graph neighborhoods and supports inductive representations [1]. Graph convolutional networks provide a related approach to semi-supervised node classification [2]. We cite these papers as examples of graph-learning methods, but we do not compare their assumptions or explain how our data construction differs from their original tasks.",
                "The bibliography contains only two model-method references. We do not search literature on citation impact, field-normalized outcomes, evaluation leakage, or prediction calibration. We therefore cannot claim novelty or state that no earlier system solves this problem. A title match in a literature database would not be enough to establish novelty.",
                "Our graph includes work links and title similarities, but we do not specify how the edges were obtained or when each edge existed. If links are added after a target paper is published, the graph can contain future information. We also do not explain whether the cited papers are available at prediction time or how unmatched identifiers are treated.",
            ]},
            {"heading": "Sampling and dataset", "paragraphs": [
                "The dataset contains 60 synthetic records selected for convenience because their titles and citations were easy to review. It includes 34 lower-tier, 17 middle-tier, and 9 top-tier works overall. A random split assigns 42 to training and 18 to testing. The test subset contains 10 lower, 5 middle, and 3 top examples. These counts sum to the stated test size.",
                "The records are not sampled from a defined field or publication period. We do not disclose the generation procedure, inclusion criteria, missing values, or whether duplicate titles appear across the split. Because the sample was assembled for convenience, the observed class proportions cannot be used to estimate prevalence in any scholarly database.",
                "The target is described as a five-year citation tier, yet thresholds are not reported. We do not state whether ties at the median or 90th percentile enter the lower or upper class. Without those rules, another analyst cannot independently reproduce the labels. The values in the confusion matrix are consistent with the stated test supports, but the labels themselves are not reproducible.",
            ]},
            {"heading": "Feature construction and model selection", "paragraphs": [
                "The title baseline uses title words. The graph model adds a mean of connected node features. We also add current lifetime citations through 2025 as a feature. The outcome is called the citations received during 2021-2025. Since this input overlaps the target period, the model receives part of the outcome it is asked to predict.",
                "We use the 18 test cases to adjust the probability threshold until the overall accuracy looks acceptable. We then report accuracy on the same 18 cases. This is not an independent test: threshold selection has used the test labels. A correct analysis would choose all model and threshold settings on training and validation data, then evaluate once on a separately held-out, later cohort.",
                "The training process is not reproducible. We omit the random seed, software versions, optimizer, number of epochs, feature scaling, and stopping criterion. We do not report how many test cases lack graph neighbors. We also do not compare with a field/year majority baseline or an early-citation baseline.",
            ]},
            {"heading": "Outcome and statistical analysis", "paragraphs": [
                "The primary metric is accuracy, computed as the diagonal count divided by 18. The title-only matrix is correct on 7 lower, 2 middle, and 2 top examples, for 11/18 or 61.1 percent. The graph matrix is correct on 8 lower, 2 middle, and 2 top examples, for 12/18 or 66.7 percent. The majority baseline predicts lower and is correct on 10/18 or 55.6 percent.",
                "The graph model exceeds the title-only model by one test example, or 5.6 percentage points. We do not calculate an uncertainty interval or a paired test. Given the test-set threshold tuning and feature overlap with the target window, the numerical difference cannot be interpreted as evidence of future forecasting ability.",
                "We report no class-specific precision, recall, calibration, coverage, subgroup performance, or error analysis. The test set has only three top-tier examples, so any top-tier rate would be unstable. Our analysis does not measure scientific merit, reproducibility, peer-review outcome, or a researcher's likely funding result.",
            ]},
            {"heading": "Results", "paragraphs": [
                "The two confusion matrices below use actual labels as rows and predicted labels as columns. The row supports match the test cohort: 10 lower, 5 middle, and 3 top-tier papers. The title-only diagonal sums to 11; the graph diagonal sums to 12. The reported percentages are rounded to one decimal place from those exact fractions.",
                "The majority baseline is 10 correct out of 18 because the lower class is the largest actual class. The model's apparent gains are small: one more correct example for GraphSAGE than for the title model. The repeated use of this test set for threshold selection means even that difference is optimistic.",
                "The results are intentionally arithmetic-consistent and scientifically weak. The paper should not be called accurate because its score exceeds the majority baseline by two examples. The data and evaluation design need replacement before the forecast can be used for any decision.",
            ], "table": {
                "title": "Table 1. Actual-by-predicted counts; n=18",
                "rows": [
                    ["Actual", "Title: lower", "Title: middle", "Title: top", "Graph: lower", "Graph: middle", "Graph: top"],
                    ["Lower (10)", "7", "3", "0", "8", "2", "0"],
                    ["Middle (5)", "2", "2", "1", "2", "2", "1"],
                    ["Top (3)", "0", "1", "2", "0", "1", "2"],
                    ["Correct / n", "11 / 18", "", "61.1%", "12 / 18", "", "66.7%"],
                ],
            }},
            {"heading": "Discussion and limitations", "paragraphs": [
                "The graph model's reported accuracy is 66.7 percent, but this is based on a convenience sample of 60 records and an 18-record test subset whose threshold was tuned after labels were inspected. The input contains citations from the same years used in the target. These design choices prevent a prospective interpretation and are more important than the small apparent difference between models.",
                "We do not report the field or year composition of the records, so a reviewer cannot identify a suitable peer group. We provide no confidence intervals, calibration, or per-class error analysis. The test class supports are 10, 5, and 3; estimates for the middle and top classes are particularly unstable. A majority baseline is not enough to show practical value.",
                "There is no analysis plan, code, data dictionary, or split manifest. The paper does not state whether any human participants or sensitive records were involved; the fixture itself contains none. The methods and data provenance should be rewritten before a real study. The current forecast must not guide hiring, funding, peer review, or publication decisions.",
            ]},
            {"heading": "Conclusion and references", "paragraphs": [
                "On an 18-record test subset, the title model has 61.1 percent accuracy and the graph model has 66.7 percent. The matrices are internally consistent, but target leakage, test-set threshold tuning, and a convenience sample make the numbers unsuitable as evidence of generalization. The first revision should fix the prediction-time cutoff and evaluation split, then rerun the analysis on a preregistered, mature cohort.",
                "This paper is a deliberately flawed test fixture. Its arithmetic is correct so the application must identify methodological issues rather than relying on inconsistent totals. It does not contain real research results and must not be cited as a scientific publication.",
                "References",
                *REFERENCES,
            ]},
        ],
    },
}


def build_pdf(filename, paper):
    path = OUTPUT / filename
    page_width, page_height = letter
    left, right = 54, page_width - 54
    body_width = right - left
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=11.2, leading=15.8, textColor=colors.HexColor("#17211D"), spaceAfter=10)
    small = ParagraphStyle("Small", fontName="Helvetica", fontSize=8.5, leading=11, textColor=colors.HexColor("#496056"), spaceAfter=7)
    table_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEBE1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#173D2D")),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#AABBB0")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.1),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ])
    canvas = __import__("reportlab.pdfgen.canvas", fromlist=["Canvas"]).Canvas(str(path), pagesize=letter)
    canvas.setTitle(TITLE)
    canvas.setAuthor("SciGraph synthetic test fixture")
    for page_number, section_indices in enumerate(PAGE_GROUPS, 1):
        y = page_height - 68
        if page_number == 1:
            title_style = ParagraphStyle("PaperTitle", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.HexColor("#173D2D"), spaceAfter=12)
            title = Paragraph(escape(TITLE), title_style)
            _, height = title.wrap(body_width, y)
            title.drawOn(canvas, left, y - height)
            y -= height + 10
            byline = Paragraph(escape("Synthetic test manuscript | 2026 | All results invented"), small)
            _, height = byline.wrap(body_width, y)
            byline.drawOn(canvas, left, y - height)
            y -= height + 8
        heading_style = ParagraphStyle("Section", fontName="Helvetica-Bold", fontSize=14.5, leading=18.5, textColor=colors.HexColor("#21674F"), spaceAfter=10)
        for section_index in section_indices:
            section = paper["pages"][section_index]
            heading = Paragraph(escape(section["heading"]), heading_style)
            _, height = heading.wrap(body_width, y)
            if y - height < 70:
                raise ValueError(f"Heading overflow on {filename}, page {page_number}.")
            heading.drawOn(canvas, left, y - height)
            y -= height + 6
            for text in section["paragraphs"]:
                para = Paragraph(escape(text), body)
                _, height = para.wrap(body_width, y)
                if y - height < 70:
                    raise ValueError(f"Content overflow on {filename}, page {page_number}.")
                para.drawOn(canvas, left, y - height)
                y -= height + body.spaceAfter
            if section.get("table"):
                table_title = Paragraph(escape(section["table"]["title"]), small)
                _, height = table_title.wrap(body_width, y)
                table_title.drawOn(canvas, left, y - height)
                y -= height + 5
                widths = [72, 57, 60, 50, 61, 63, 50]
                data = [[Paragraph(escape(str(cell)), ParagraphStyle("Cell", fontName="Helvetica-Bold" if r == 0 else "Helvetica", fontSize=7.1, leading=9)) for cell in row] for r, row in enumerate(section["table"]["rows"])]
                table = Table(data, colWidths=widths, repeatRows=1)
                table.setStyle(table_style)
                _, height = table.wrap(body_width, y)
                if y - height < 70:
                    raise ValueError(f"Table overflow on {filename}, page {page_number}.")
                table.drawOn(canvas, left, y - height)
        canvas.setFillColor(colors.HexColor("#21674F"))
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(left, page_height - 35, "SYNTHETIC MANUSCRIPT REVIEW TEST - NOT A REAL STUDY")
        canvas.setStrokeColor(colors.HexColor("#DCE8E1"))
        canvas.line(left, page_height - 42, right, page_height - 42)
        canvas.setStrokeColor(colors.HexColor("#DCE8E1"))
        canvas.line(left, 43, right, 43)
        canvas.setFillColor(colors.HexColor("#53675F"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(left, 29, "SciGraph synthetic manuscript test set")
        canvas.drawRightString(right, 29, f"Page {page_number} of {len(PAGE_GROUPS)}")
        canvas.showPage()
    canvas.save()
    return path


if __name__ == "__main__":
    for name, paper in PAPERS.items():
        result = build_pdf(name, paper)
        print(f"{result.relative_to(ROOT)} ({len(PAGE_GROUPS)} pages)")
