# Research Ethics and Data Availability

The study uses prepared residence-ZIP-quarter healthcare utilization counts for Florida emergency department and inpatient settings, derived from Florida Agency for Health Care Administration (AHCA) administrative data under the study's Florida Department of Health (FDOH) access arrangements, together with publicly sourced environmental and geographic data. These are selected-extract record counts, not necessarily deduplicated encounters or unique persons. The reference computational audit used the prepared analytical source; primary encounter-level extraction, deduplication, and reporting completeness were not independently re-extracted or verified.

## Ethics and access

The applicable institutional human-subjects determination, protocol identifier (if applicable), coverage of the model extension, data-use agreement (including approval to share derived data and verification results), and any consent/waiver determination must be confirmed by the investigators and the relevant institution/data custodian before manuscript submission or further disclosure. No IRB approval, exemption, waiver, agreement number, or blanket consent is asserted without the corresponding documentation. New independent validation requires confirmation that the approvals/agreements cover its dataset and use.

## Public and restricted materials

Public materials: executable analysis code, synthetic examples, model search design, prepared public-source environmental/area population inputs, provenance, checksums, and aggregate computational verification status. Environmental sources are credited in Data/DATA_SOURCES.md; they retain their separate terms. The repository does not provide healthcare records, ZIP-quarter encounter outcomes, health-history features or integrated analytical panels, fitted health-derived models, row-level predictions, private numerical verification tables, or unpublished outcome-derived results.

Restricted materials: the prepared healthcare analytical archive, independent calculation workbook, reconciliation audits, private analytical panels, fitted-model and refit evidence, and detailed run receipts are available **only** through a data-custodian-approved institutional mechanism to reviewers whose access is authorized. The corresponding investigator may coordinate a request; a code-repository link, reasonable request, or journal reviewer role alone does not grant access. Reviewers should contact the research team via the repository maintainer (ma23ch) without posting confidential information, stating the specific verification requested; the institutional custodian determines permitted scope, approved environment, required agreements/training, disclosure review, access duration and return/deletion requirements. No public or unrestricted reviewer-access promise is made.

Public verification of the software does not require health data. The complete real-data replication does. The original full refit and authorized checks verify analytic reproducibility, not primary source extraction, clinical validity or legal compliance. Do not commit controlled outputs to this repository.

Official resources:
- [AHCA Office of Data Collection & Quality Assurance](https://ahca.myflorida.com/agency-administration/florida-center-for-health-information-and-transparency/office-of-data-collection-quality-assurance.html)
- [FSU Office for Human Subjects Protection](https://www.research.fsu.edu/research-offices/ohsp/)
- [FSU research agreements and human studies](https://www.research.fsu.edu/research-offices/ohsp/research-agreements-and-human-studies/)

**Author disclosure:** ChatGPT assisted with analysis-code development and technical documentation. The author team extensively reviewed and tested the code and retains responsibility for the analysis, results, and interpretation. The authors should separately confirm any manuscript-writing assistance and required journal disclosure before submission.
