---
license: apache-2.0
configs:
- config_name: default
  data_files:
  - split: test
    path: "AA-LCR_Dataset.csv"
---

# Artificial Analysis Long Context Reasoning (AA-LCR) Dataset

AA-LCR includes 100 hard text-based questions that require reasoning across multiple real-world documents, with each document set averaging ~100k input tokens. Questions are designed such that answers cannot be directly retrieved from documents and must instead be reasoned from multiple information sources.

## New in Version 1.1 (September 2026)

- **Sixteen corrected answer keys.** Each one was re-verified against the question's own source documents. Most were values stored as a decimal fraction where the question asked for a percentage (question 28, `0.658`, is now `65.8%`), or a date stored as a spreadsheet serial number (question 40, `45444`, is now `June 2024`). Four were corrections to the answer itself rather than its notation: questions 10, 25, 30 and 67.
- **A judge system prompt.** The equality checker previously ran with no system prompt, which left it to improvise on unit conversion, notation and multi-value answers one call at a time. See Scoring Approach below.

The questions and the document sets are unchanged. Scores measured on version 1.0.0 are not directly comparable with scores measured on version 1.1.

Version 1.0.0 remains available at revision [`bdae010`](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/tree/bdae010bbce259820c0e34c1d7cce210d966fb75), so earlier results stay reproducible:

```python
csv_path = hf_hub_download(
    repo_id="ArtificialAnalysis/AA-LCR",
    filename="AA-LCR_Dataset.csv",
    repo_type="dataset",
    revision="bdae010bbce259820c0e34c1d7cce210d966fb75",
)
```

## Dataset Development

AA-LCR was created through a rigorous multi-phase process involving several members of the Artificial Analysis research team and more than a dozen undergraduate students who were engaged on a short-term contract basis to write and/or validate questions.

**Document Curation**: We selected diverse document sets (company reports, government consultations, legal documents, academic papers) averaging ~100,000 tokens each, representing real materials knowledge workers analyze.

**Question Creation**: Undergraduate students from various disciplines developed questions with access via a dataset development dashboard to non-frontier test models to validate question difficulty (GPT-4o-mini, Llama-3.1-70B, Gemini 1.5 Flash). These models were specifically chosen to give creators a sense of AI capabilities without access to frontier models, preventing adversarial selection against particular frontier models. Creators were instructed to develop practical questions requiring multi-document reasoning, and to ensure that the questions were sufficiently hard for the above models to fail to get them right.

**Human Validation**: Every question was verified through human testing:

- Evaluators answered questions using the same document sets provided to AI models
- Human performance revealed the benchmark's challenging nature - individual evaluators achieved modest accuracy rates, typically answering 40-60% of questions correctly on the first attempt
- However, when presented with correct answers, evaluators showed high agreement confirming question validity and demonstrating that while difficult, the questions had clear, defensible answers
- Questions failing verification were revised or discarded
- Every question in AA-LCR was answered correctly by at least one human tester, ensuring all questions have verified solutions

This approach validates that AA-LCR tests genuine reasoning capabilities rather than obscure knowledge, while acknowledging the inherent difficulty of long context reasoning tasks even for human experts.

## Technical Details

AA-LCR comprises 100 questions across 7 types of text-only documents (i.e. Company Reports, Industry Reports, Government Consultations, Academia, Legal, Marketing Materials and Survey Reports). Multiple independent documents, forming a Document Set with a total length of ~100k tokens are passed as context for each question. For instance, the Company Documents topic includes separate document sets containing 2023 and 2024 company reports, respectively.

Each question requires using the Document Set and applying general and mathematical reasoning.

<div class="overflow-x-auto my-6">
  <table class="min-w-full border border-gray-300 bg-white">
    <thead class="bg-gray-50">
      <tr>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Parent Category</th>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Total Questions</th>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Total Document Sets</th>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Total Documents</th>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Total Tokens</th>
        <th class="border border-gray-300 px-4 py-3 text-left text-sm font-semibold text-gray-900">Average Token Per Document Set</th>
      </tr>
    </thead>
    <tbody class="divide-y divide-gray-200">
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Company Documents</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">63</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">16</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">92</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">1,476,239</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">92,265</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Industry Reports</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">8</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">4</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">18</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">410,698</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">102,675</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Government Consultations</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">11</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">3</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">60</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">325,254</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">108,418</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Academia</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">5</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">2</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">14</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">223,776</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">111,888</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Legal</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">6</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">2</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">23</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">233,050</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">116,525</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Marketing</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">6</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">2</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">16</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">217,694</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">108,847</td>
      </tr>
      <tr class="hover:bg-gray-50">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">Survey Reports</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">1</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">1</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">11</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">93,046</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900">93,046</td>
      </tr>
      <tr class="bg-gray-100 font-semibold">
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">Full Dataset</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">100</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">30</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">234</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">2,979,757</td>
        <td class="border border-gray-300 px-4 py-3 text-sm text-gray-900 font-bold">99,325</td>
      </tr>
    </tbody>
  </table>
</div>

**Sample Question:**

```json
For the company and quarter where the company reported a 13.5% decline on the prior quarters operating income. What was their adjusted EBITDA? List the company name and adjusted EBITDA

Answer: Equinix, $901 million
```

Examples of other types of questions include:

- **Financial Analysis and Comparative Metrics:** Extract financial data and calculate performance metrics
- **Legal and Regulatory Interpretation**: Identify cases/policies under exclusion rules, interpret outcomes and applicability and surface cited sections/definitions
- **Multi-Document Information Synthesis:** Find and connect information scattered across multiple documents to identify themes and correlate data points
- **Temporal and Conditional Logic Analysis:** Track time-series trends, implement conditional decision rules, and determine threshold-based alerts or actions
- **Research and Classification:** Analyze patterns, classify and identify relevant documents to recall specific information

**Prompt Template:**

We load the relevant documents for each question into context in the same prompt as the question text. Pre-extracted document text can be found in AA-LCR_extracted-text.zip.

```python
documents_text = "\n\n".join(f"BEGIN DOCUMENT {i + 1}:\n{doc}\nEND DOCUMENT {i + 1}" for i, doc in enumerate(docs))
prompt = """BEGIN INPUT DOCUMENTS

{documents_text}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION
"""
```

Reported token counts per question are based on the completed prompt, using the `cl100k_base` tokenizer from `tiktoken`.

The order in which documents are loaded in matters - they should be added to the prompt template in the order of the filenames in `data_source_filenames`. Below are code snippets showing how we read the questions and extracted text files from disk.

```
def load_questions(self) -> list[dict]:
    """Load LCR questions from HuggingFace dataset"""
    csv_path = hf_hub_download(
        repo_id="ArtificialAnalysis/AA-LCR",
        filename="AA-LCR_Dataset.csv",
        repo_type="dataset",
    )

    questions = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Parse data_source_filenames as ordered list
            if "data_source_filenames" in row and isinstance(row["data_source_filenames"], str):
                row["data_source_filenames"] = row["data_source_filenames"].split(";")

            # Parse answer as list (semicolon-separated criteria)
            if "answer" in row and isinstance(row["answer"], str):
                row["answer"] = row["answer"].split(";")
            questions.append(row)

    return questions

def get_document_set(
    self, dataset_folder: str, document_category: str, document_set_id: str, data_source_filenames: list[str]
) -> list[str]:
    """Get document set for a question in the order specified by data_source_filenames"""

    # Documents are extracted to lcr/lcr/{category}/{set_id}/ from the HuggingFace zip
    document_set_path = os.path.join(dataset_folder, document_category, document_set_id)

    document_texts = []
    for filename in data_source_filenames:
        document_path = os.path.join(document_set_path, filename)
        with open(document_path, encoding="utf-8") as f:
            document_texts.append(f.read())
    return document_texts
```

## Scoring Approach

We use an LLM-based equality checker to evaluate responses. The checker receives a system prompt and a user prompt.

System prompt:

```
Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:

- Numbers should still match when they are the same value written differently, e.g., a
  percentage, a count of percentage points, and the equivalent decimal fraction are the same
  value: 0.675, "67.5%" and "67.5 percentage points" all match. So do different scales
  (thousand, million, bn) and different notations (thousands separators, currency symbols,
  LaTeX markup, and numbers written as words).
- Where the question asks for a particular format (e.g., a percentage, a number of decimal
  places, a unit, a rounding, or an ordering) the CANDIDATE ANSWER must meet it. If the
  question asks for no particular format, accept any equivalent form.
- In cases where the question asks for an ordered list, a title, honorific or article added
  to an entry in the CANDIDATE ANSWER can change where that entry sorts. Accept the ordering
  if it is correct either with those additions or without them.
- Grade the value the CANDIDATE ANSWER finally commits to, and it must commit to one. Values
  reached while working, and alternatives it considers and sets aside, do not count. If it
  offers several values without selecting one, it is incorrect even if one of them is right.
  Hedging is fine as long as one clearly definitive answer is given.
```

User prompt:

```
Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: START QUESTION {question}

END QUESTION

The OFFICIAL ANSWER: {official_answer}

END OFFICIAL ANSWER

BEGIN CANDIDATE ANSWER TO ASSESS

{candidate_answer}

END CANDIDATE ANSWER TO ASSESS

Reply as JSON, with a verdict of CORRECT or INCORRECT.
```

GPT-5.6 Luna (medium) is used as the equality checker model.

The prompts above are those used from version 1.1 onwards.

<details>
<summary>Version 1.0.0 scoring prompt</summary>

Version 1.0.0 runs without a system prompt, and with the following user prompt:

```
Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: START QUESTION {question}

END QUESTION

The OFFICIAL ANSWER: {official_answer}

END OFFICIAL ANSWER

BEGIN CANDIDATE ANSWER TO ASSESS

{candidate_answer}

END CANDIDATE ANSWER TO ASSESS

Reply only with CORRECT or INCORRECT.
```

</details>

## Access and Citation

The AA-LCR dataset is available at [https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR).

If you use AA-LCR in your research, please cite:

```json
@dataset{artificialanalysis2025lcr,
  title={Artificial Analysis Long Context Reasoning Benchmark(LCR)},
  author={Artificial Analysis Team},
  year={2025},
  publisher={Artificial Analysis, Inc.}
}
```

## License

**Question set**: Licensed under the Apache License 2.0

**Document set**: Provided as a text representation of documents publicly available at time of dataset creation. We do not claim copyright or place any license over this data.
