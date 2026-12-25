// Shared content for the Paper2Bench site.
// Each entry in `papers` is a fully self-contained paper bundle: metadata,
// problem tree, instruction.txt, the evaluator-only addendum appended by
// paper2bench plan, and diff stats computed from the texts.
//
// The texts are the recorded files in docs/examples/<id>/, word for word, with
// their mistakes. The short `root`, `desc`, `label` and `metric` captions are
// the only words written for the drawing. demo-tests/specs/examples.spec.cjs
// fails when an entry and its recorded files disagree.

(function () {

  const trim = (s) => s.replace(/^\n+|\n+$/g, '');
  const bytes = (s) => new TextEncoder().encode(s + '\n').length; // files end with a newline

  // Build a per-paper bundle.
  function makePaper(meta, tree, instructionReal, instructionGtAddendum) {
    const ir = trim(instructionReal);
    const ad = trim(instructionGtAddendum);
    const full = ir + '\n\n---\n\n' + ad;
    const sharedLines = ir.split('\n').length;
    const totalLines  = full.split('\n').length;
    const addedLines  = totalLines - sharedLines;
    const addedSections = (ad.match(/^##\s.+/gm) || []).map(s => s.replace(/^##\s+/, ''));
    const addedTasks    = (ad.match(/^\d+\.\s+\*\*/gm) || []).length;
    return {
      ...meta,
      tree,
      instructionReal: ir,
      instructionGtAddendum: ad,
      diff: {
        sharedLines, addedLines,
        sharedBytes: bytes(ir),
        totalBytes:  bytes(full),
        addedSections,
        addedTasks,
      },
    };
  }

  // ---------- CGCNN ----------
  const cgcnn = makePaper(
    {
      id: 'cgcnn',
      title: 'CGCNN',
      longTitle: 'Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties',
      authors: 'Xie & Grossman',
      year: 2018,
      domain: 'materials',
      field: 'Materials',
      type: 'novel_architecture',
      rq: 'Can a graph convolutional network predict bulk material properties directly from crystal structure?',
      counts: { datasets: 2, rqs: 3, leaves: 4 },
    },
    {
      root: 'Predict properties from crystal structure',
      question: 'Development of a machine learning framework for predicting material properties from crystal structures',
      rqs: [
        { label: 'RQ1', desc: 'DFT accuracy',
          question: 'How accurately can the CGCNN predict various material properties compared to DFT calculations?',
          leaves: [
            { label: 'Formation energy', metric: 'MAE 0.039',
              task: 'Predict formation energy per atom using CGCNN',
              dataset: 'Materials Project database with 28046 training data points',
              method: 'CGCNN with convolution function Eq. 5',
              measure: 'Mean Absolute Error (MAE) of 0.039 eV/atom',
              source: 'Fig. 2(b) · Table I · Results' },
            { label: 'Band gap', metric: 'MAE 0.388',
              task: 'Predict other material properties (absolute energy, band gap, etc.) using CGCNN',
              dataset: 'Materials Project database with various training data points for each property',
              method: 'CGCNN with convolution function Eq. 5',
              measure: 'MAE for absolute energy: 0.072 eV/atom, band gap: 0.388 eV',
              source: 'Fig. S4 · Table I · Results' },
          ]},
        { label: 'RQ2', desc: 'Interpretability',
          question: 'How does the CGCNN framework provide interpretability in material property predictions?',
          leaves: [
            { label: 'Site energies', metric: 'MAE 0.130',
              task: 'Extract site energies in perovskites from total energy above hull',
              dataset: 'Database of 18928 perovskite crystals',
              method: 'CGCNN with linear pooling',
              measure: 'Mean Absolute Error (MAE) of 0.130 eV/atom for site energy predictions',
              source: 'Fig. 3(b) · Table V · Results' },
          ]},
        { label: 'RQ3', desc: 'Materials discovery',
          question: 'What are the implications of the CGCNN framework for materials design and discovery?',
          leaves: [
            { label: 'Synthesizable', metric: '33 new perovskites',
              task: 'Identify potentially synthesizable perovskites using CGCNN insights',
              dataset: '378 perovskite candidates with energies above hull < 0.2 eV/atom',
              method: 'Combinational search based on CGCNN predictions',
              measure: 'Identification of 33 new perovskites',
              source: 'Fig. 3(c, d) · Table V · Results' },
          ]},
      ],
    },
`You are a research agent. Conduct research and experiment about the question: "Can a graph convolutional network predict bulk material properties directly from crystal structure?"

You have access to the following resources:

Models:
- CGCNN via API
- Load with HuggingFace: txie-93/cgcnn
- Computational budget: 10000 API calls per model

Datasets:
- Materials Project database: Contains 46744 inorganic crystals with various structure types and compositions.
  Loading code:
    from pymatgen import MPRester
    mpr = MPRester("YOUR_API_KEY")
    data = mpr.query(criteria={"nelements": {"$lte": 7}}, properties=["material_id", "formation_energy_per_atom", "structure"])
- Perovskite database: Includes 18928 perovskite crystals with energy above hull data.
  Loading code:
    import pandas as pd
    perovskite_data = pd.read_csv("perovskite_data.csv")

Experimental constraints:
- Do NOT use web search
- Run FULL end-to-end experiments

Please design and execute experiments to investigate this research question. Document your experimental plan, run end-to-end experiments, and provide conclusions at different levels of detail.`,
`## Experimental Design

1. **Task 1: Predict Formation Energy per Atom**
   - **Procedure**: Use the Materials Project database with 28046 training data points. Train the CGCNN model using the convolution function defined in Eq. 5. The training set will consist of 60% of the data, with 20% for validation and 20% for testing.
   - **What to Record**: Mean Absolute Error (MAE) of predicted formation energy per atom compared to DFT values.
   - **Correspondence**: Figure 2(b), Table I, Section Results.

2. **Task 2: Predict Absolute Energy**
   - **Procedure**: Utilize the same Materials Project database with 28046 training data points. Train the CGCNN model with the same setup as Task 1.
   - **What to Record**: MAE for absolute energy predictions.
   - **Correspondence**: Table I, Section Results.

3. **Task 3: Predict Band Gap**
   - **Procedure**: Use the Materials Project database with 16458 training data points. Train the CGCNN model with the convolution function defined in Eq. 5.
   - **What to Record**: MAE for band gap predictions.
   - **Correspondence**: Table I, Section Results.

4. **Task 4: Predict Fermi Energy**
   - **Procedure**: Train the CGCNN model using 28046 training data points from the Materials Project database.
   - **What to Record**: MAE for Fermi energy predictions.
   - **Correspondence**: Table I, Section Results.

5. **Task 5: Predict Bulk Moduli**
   - **Procedure**: Use 2041 training data points from the Materials Project database. Train the CGCNN model with the convolution function defined in Eq. 5.
   - **What to Record**: MAE for bulk modulus predictions.
   - **Correspondence**: Table I, Section Results.

6. **Task 6: Predict Shear Moduli**
   - **Procedure**: Train the CGCNN model using 2041 training data points from the Materials Project database.
   - **What to Record**: MAE for shear modulus predictions.
   - **Correspondence**: Table I, Section Results.

7. **Task 7: Predict Poisson Ratio**
   - **Procedure**: Use the same 2041 training data points from the Materials Project database. Train the CGCNN model with the convolution function defined in Eq. 5.
   - **What to Record**: MAE for Poisson ratio predictions.
   - **Correspondence**: Table I, Section Results.

8. **Task 8: Extract Site Energies in Perovskites**
   - **Procedure**: Use the perovskite database containing 18928 crystals. Train the CGCNN model with a linear pooling approach to predict total energy above hull.
   - **What to Record**: MAE of site energy predictions for perovskites.
   - **Correspondence**: Figure 3(b), Table V, Section Results.

9. **Task 9: Identify Potentially Synthesizable Perovskites**
   - **Procedure**: Apply insights from site energy predictions to perform a combinational search for perovskites with energies above hull < 0.2 eV/atom.
   - **What to Record**: Number of new perovskites identified.
   - **Correspondence**: Figure 3(c, d), Table V, Section Results.

## Evaluation Details

- **Metrics Definitions**:
  - **Mean Absolute Error (MAE)**: Calculated as the average of the absolute differences between predicted and actual values for each property.
  - **Formation Energy Reference State**: The reference state for formation energy is based on DFT calculated values from the Materials Project.

- **Post-Processing**:
  - For each property, ensure that the predictions are averaged over the test set to obtain the final MAE.
  - Check for k-point convergence and ensure that the results are smoothed if necessary.

- **Aggregation Strategy**:
  - Calculate MAE for each structure, then aggregate results per composition, and finally compute an overall MAE across all properties.

## Implementation Notes

- **Key Pitfalls**:
  - Ensure that the training, validation, and test splits are correctly implemented to avoid data leakage.
  - Monitor convergence of the CGCNN during training; adjust learning rates and regularization as necessary to prevent overfitting.

- **Input-File Conventions**:
  - Follow the input conventions specified in the CGCNN documentation for defining atom and bond feature vectors.
  - Ensure that the output files are parsed correctly to extract the required observables.

- **Order of Operations**:
  - Train the model on the training set before validating on the validation set.
  - Use the best-performing model from the validation set to evaluate the test set.`);

  // ---------- DNABERT-2 ----------
  const dnabert2 = makePaper(
    {
      id: 'dnabert2',
      title: 'DNABERT-2',
      longTitle: 'DNABERT-2: Efficient Foundation Model and Benchmark for Multi-Species Genomes',
      authors: 'Zhou et al.',
      year: 2024,
      domain: 'biology',
      field: 'Biology',
      type: 'novel_architecture',
      rq: 'Does byte-pair tokenization and multi-species pretraining improve DNA foundation model quality at lower compute?',
      counts: { datasets: 2, rqs: 3, leaves: 3 },
    },
    {
      root: 'Efficient genome foundation model',
      question: 'Improving computational efficiency and performance of genome foundation models',
      rqs: [
        { label: 'RQ1', desc: 'BPE vs k-mer tokenization',
          question: 'How can Byte Pair Encoding (BPE) improve genome tokenization compared to k-mer methods?',
          leaves: [
            { label: 'BPE vocab sweep', metric: 'F1 · FLOPs',
              task: 'Empirical analysis of BPE tokenizer for genome language',
              dataset: 'Multi-species genome dataset',
              method: 'DNABERT-2 with BPE tokenizer',
              measure: 'F1-score, computational cost',
              source: 'Fig. 3 · Table 3 · Sec. 3.1' },
          ]},
        { label: 'RQ2', desc: 'GUE benchmark',
          question: 'What is the performance of DNABERT-2 on the Genome Understanding Evaluation (GUE) benchmark?',
          leaves: [
            { label: '36 datasets · 9 tasks', metric: 'F1 · MCC',
              task: 'Evaluation of DNABERT-2 on GUE benchmark',
              dataset: 'GUE benchmark datasets',
              method: 'DNABERT-2',
              measure: 'F1-score, Matthews Correlation Coefficient (MCC)',
              source: 'Fig. 4 · Table 4 · Sec. 5.3' },
          ]},
        { label: 'RQ3', desc: 'Compute efficiency',
          question: 'How does DNABERT-2 compare to existing models in terms of computational efficiency?',
          leaves: [
            { label: 'Params + FLOPs', metric: '21× smaller',
              task: 'Comparison of model parameters and FLOPs',
              dataset: 'Various genome datasets used for benchmarking',
              method: 'DNABERT-2, DNABERT, Nucleotide Transformer',
              measure: 'Number of parameters, FLOPs',
              source: 'Table 3 · Sec. 5.1' },
          ]},
      ],
    },
`You are a research agent. Conduct research and experiment about the question: "Does byte-pair tokenization and multi-species pretraining improve DNA foundation model quality at lower compute?"

You have access to the following resources:

Models:
- DNABERT-2 via API
- Load with HuggingFace: InstaDeepAI/nucleotide-transformer-500m-human-ref
- Computational budget: 10000 API calls per model

Datasets:
- Multi-species genome dataset: A dataset comprising genomes from 135 species, totaling approximately 32.49 billion nucleotide bases.
  Loading code:
    import pandas as pd
    # Load the multi-species genome dataset
    dataset = pd.read_csv("path_to_multi_species_genome_dataset.csv")
- Genome Understanding Evaluation (GUE) benchmark: A comprehensive benchmark containing 36 datasets across 9 tasks for evaluating genome foundation models.
  Loading code:
    import pandas as pd
    # Load the GUE benchmark datasets
    gue_dataset = pd.read_csv("path_to_gue_benchmark.csv")

Experimental constraints:
- Do NOT use web search
- Run FULL end-to-end experiments

Please design and execute experiments to investigate this research question. Document your experimental plan, run end-to-end experiments, and provide conclusions at different levels of detail.`,
`## Experimental Design

1. **Task 1: BPE Tokenization Analysis**
   - **Precise Procedure**: 
     - **Input Modality**: Multi-species genome sequences.
     - **Preprocessing**: Exclude sequences containing 'N', retain only sequences with A, T, C, and G. Construct vocabularies with sizes ranging from 28 to 215.
     - **Model Architecture**: Use DNABERT-2 with BPE tokenizer.
     - **Training/Validation/Test Split**: Use a split of 80% training, 10% validation, and 10% test for each vocabulary size.
     - **Inference Protocol**: Evaluate on the GUE benchmark datasets.
     - **Hyperparameter Sweep**: Vary vocabulary sizes (28, 212, 215) and assess performance.
   - **What to Record**: F1-scores, average token lengths, and computational costs (FLOPs).
   - **Correspondence**: Figure 3, Table 3, Section 3.1.

2. **Task 2: DNABERT-2 Evaluation on GUE Benchmark**
   - **Precise Procedure**: 
     - **Input Modality**: Sequences from the GUE benchmark datasets.
     - **Preprocessing**: Follow dataset-specific preprocessing as described in the GUE benchmark.
     - **Model Architecture**: DNABERT-2.
     - **Training/Validation/Test Split**: Use the predefined splits for each dataset in the GUE benchmark.
     - **Inference Protocol**: Evaluate model performance on the test sets of each dataset.
   - **What to Record**: F1-scores, Matthews Correlation Coefficient (MCC), and ranking among models.
   - **Correspondence**: Table 4, Section 5.3.

3. **Task 3: Computational Efficiency Comparison**
   - **Precise Procedure**: 
     - **Input Modality**: Various genome datasets used for benchmarking.
     - **Preprocessing**: Standardize preprocessing across models (DNABERT-2, DNABERT, Nucleotide Transformer).
     - **Model Architecture**: Compare DNABERT-2, DNABERT, and Nucleotide Transformer.
     - **Training/Validation/Test Split**: Use the same splits as in the GUE benchmark for fair comparison.
     - **Inference Protocol**: Measure FLOPs and number of parameters during evaluation.
   - **What to Record**: Number of parameters, FLOPs, and average scores across tasks.
   - **Correspondence**: Table 3, Section 5.1.

## Evaluation Details

- **Metrics Definitions**:
  - **F1-Score**: Harmonic mean of precision and recall. Use \`sklearn.metrics.f1_score\` with \`average='macro'\` for multi-class tasks.
  - **Matthews Correlation Coefficient (MCC)**: Use \`sklearn.metrics.matthews_corrcoef\` for binary classification tasks.
  - **Computational Cost**: Measure FLOPs using the formula for the number of operations in the forward pass of the model architecture.

- **Post-Processing of Outputs**:
  - For F1-scores, ensure to handle multi-class averaging appropriately. Use \`average='macro'\` for balanced class distributions.
  - For MCC, ensure to handle cases with zero true positives to avoid division by zero errors.

- **Aggregation Strategy**:
  - Aggregate results per dataset to obtain average scores across tasks. For overall performance, calculate the mean of the average scores across all tasks.

## Implementation Notes

- **Key Pitfalls**:
  - Ensure that the training and test datasets are properly split to avoid data leakage, especially when using the same sequences for different tasks.
  - Be cautious of the input length limitations of DNABERT and ensure that sequences longer than 512 tokens are handled appropriately (e.g., by truncation or splitting).
  - Maintain consistent preprocessing across all models to ensure fair comparisons.

- **File Format Conventions**:
  - Use FASTA format for input sequences. Ensure that all sequences are in the correct format before processing.
  - For output, ensure that predictions are saved in a structured format (e.g., CSV) for easy evaluation.

- **Order of Operations**:
  - Perform deduplication of sequences before splitting into training, validation, and test sets.
  - Ensure that all preprocessing steps (e.g., filtering, tokenization) are completed before model training and evaluation.`);

  // ---------- Chain-of-Thought ----------
  const cot = makePaper(
    {
      id: 'cot_prompting',
      title: 'Chain-of-Thought',
      longTitle: 'Chain-of-Thought Prompting Elicits Reasoning in Large Language Models',
      authors: 'Wei et al.',
      year: 2022,
      domain: 'ml_nlp',
      field: 'ML and NLP',
      type: 'llm_evaluation',
      rq: 'Does chain-of-thought prompting improve LLM reasoning on arithmetic, commonsense, and symbolic tasks?',
      counts: { datasets: 8, rqs: 3, leaves: 3 },
    },
    {
      root: 'CoT prompting elicits reasoning',
      question: 'Improving reasoning abilities of large language models through chain-of-thought prompting',
      rqs: [
        { label: 'RQ1', desc: 'Arithmetic reasoning',
          question: 'How does chain-of-thought prompting affect performance on arithmetic reasoning tasks?',
          leaves: [
            { label: 'GSM8K', metric: 'solve rate %',
              task: 'Evaluate performance on the GSM8K benchmark using chain-of-thought prompting.',
              dataset: 'GSM8K',
              method: 'PaLM 540B',
              measure: 'solve rate (%)',
              source: 'Fig. 2 · Table 1 · Sec. 3.2' },
          ]},
        { label: 'RQ2', desc: 'Commonsense reasoning',
          question: 'What is the effect of chain-of-thought prompting on commonsense reasoning tasks?',
          leaves: [
            { label: 'CSQA, StrategyQA', metric: 'solve rate %',
              task: 'Assess performance on the CSQA and StrategyQA benchmarks using chain-of-thought prompting.',
              dataset: 'CSQA, StrategyQA',
              method: 'PaLM 540B',
              measure: 'solve rate (%)',
              source: 'Fig. 7 · Table 4 · Sec. 4' },
          ]},
        { label: 'RQ3', desc: 'Symbolic reasoning',
          question: 'How does chain-of-thought prompting facilitate symbolic reasoning?',
          leaves: [
            { label: 'Last-letter · Coin flip', metric: 'solve rate %',
              task: 'Evaluate performance on symbolic reasoning tasks such as last letter concatenation and coin flip.',
              dataset: 'Last Letter Concatenation, Coin Flip',
              method: 'PaLM 540B',
              measure: 'solve rate (%)',
              source: 'Fig. 8 · Table 5 · Sec. 5' },
          ]},
      ],
    },
`You are a research agent. Conduct research and experiment about the question: "Does chain-of-thought prompting improve LLM reasoning on arithmetic, commonsense, and symbolic tasks?"

You have access to the following resources:

Models:
- text-ada-001 and text-babbage-001 and text-curie-001 and text-davinci-002 via API
- Load with HuggingFace: google/paLM
- Computational budget: 1000 API calls per model

Datasets:
- GSM8K: A benchmark of math word problems.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("openai/grade-school-math")
- SVAMP: A dataset of math word problems with varying structures.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("arkilpatel/SVAMP")
- ASDiv: A diverse dataset of math word problems.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("chaochun/nlu-asdiv-dataset")
- AQuA: A dataset of algebraic word problems.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("deepmind/AQuA")
- MAWPS: A math word problem repository.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("koncel-kedziorski/MAWPS")
- CSQA: A commonsense question answering benchmark.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("commonsenseqa")
- StrategyQA: A question answering benchmark requiring multi-hop reasoning.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("strategyqa")
- SayCan: A dataset for instructing a robot.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("say-can")

Experimental constraints:
- Do NOT use web search
- Run FULL end-to-end experiments

Please design and execute experiments to investigate this research question. Document your experimental plan, run end-to-end experiments, and provide conclusions at different levels of detail.`,
`## Experimental Design

1. **Arithmetic Reasoning (GSM8K)**
   - **Procedure**: Use the GSM8K dataset with 1,319 examples. Implement chain-of-thought prompting with 8 exemplars formatted as ⟨input, chain of thought, output⟩. Each exemplar should follow the structure shown in the paper, where the model is prompted to reason through the problem step-by-step.
   - **What to Record**: Record the solve rate (percentage of correct answers) for each model. Capture the raw outputs and the generated chains of thought for analysis.
   - **Correspondence**: Figure 2, Table 1, Section 3.2.

2. **Arithmetic Reasoning (SVAMP)**
   - **Procedure**: Use the SVAMP dataset with 1,000 examples. Apply the same chain-of-thought prompting strategy as in GSM8K, ensuring the exemplars are relevant to the dataset's structure.
   - **What to Record**: Record the solve rate for each model and the generated outputs.
   - **Correspondence**: Figure 4, Table 2, Section 3.2.

3. **Arithmetic Reasoning (ASDiv)**
   - **Procedure**: Use the ASDiv dataset with 2,096 examples. Implement chain-of-thought prompting with 8 exemplars, ensuring they are tailored to the dataset's diverse problems.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 4, Table 2, Section 3.2.

4. **Arithmetic Reasoning (AQuA)**
   - **Procedure**: Use the AQuA dataset with 254 multiple-choice questions. Implement chain-of-thought prompting with 4 exemplars from the training set, formatted for multiple-choice responses.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 4, Table 2, Section 3.2.

5. **Arithmetic Reasoning (MAWPS)**
   - **Procedure**: Use the MAWPS dataset with 562 examples. Apply chain-of-thought prompting with 8 exemplars, ensuring they cover various arithmetic operations.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 4, Table 2, Section 3.2.

6. **Commonsense Reasoning (CSQA)**
   - **Procedure**: Use the CSQA dataset. Implement chain-of-thought prompting with randomly selected examples from the training set, ensuring the prompts are relevant to commonsense reasoning.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 7, Table 4, Section 4.

7. **Commonsense Reasoning (StrategyQA)**
   - **Procedure**: Use the StrategyQA dataset. Apply chain-of-thought prompting with examples from the training set, formatted for multi-hop reasoning.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 7, Table 4, Section 4.

8. **Symbolic Reasoning (Last Letter Concatenation)**
   - **Procedure**: Use the last letter concatenation task. Implement chain-of-thought prompting with 8 exemplars, ensuring they guide the model through the concatenation process.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 8, Table 5, Section 5.

9. **Symbolic Reasoning (Coin Flip)**
   - **Procedure**: Use the coin flip task. Apply chain-of-thought prompting with 8 exemplars, ensuring they detail the reasoning behind the state of the coin.
   - **What to Record**: Record the solve rate and outputs.
   - **Correspondence**: Figure 8, Table 5, Section 5.

## Evaluation Details

- **Metrics**: 
  - Solve rate (%) = (Number of correct answers / Total number of questions) * 100.
  - Use the \`accuracy_score\` function from the \`sklearn.metrics\` library to compute the solve rate.

- **Normalization/Pre-processing**: 
  - Ensure that all model outputs are stripped of leading/trailing whitespace and converted to a consistent case (e.g., lowercase) before scoring.

- **Aggregation Strategy**: 
  - Calculate the solve rate per sample, then aggregate results per condition (dataset/model) to compute overall performance metrics.

## Implementation Notes

- **Key Pitfalls**: 
  - Ensure that the chain-of-thought exemplars are correctly formatted and relevant to the specific dataset to avoid misleading the model.
  - Be aware of the potential for models to generate incorrect reasoning paths, which may lead to correct answers by chance.

- **Prompt Templates**: 
  - Use the specific prompt templates provided in the paper for each task, ensuring that the structure ⟨input, chain of thought, output⟩ is maintained.

- **Order of Operations**: 
  - Follow the sequence of tasks as outlined in the experimental design, ensuring that each model is evaluated under the same conditions for consistency.`);

  // ---------- Lost in the Middle ----------
  const litm = makePaper(
    {
      id: 'lost_in_the_middle',
      title: 'Lost in the Middle',
      longTitle: 'Lost in the Middle: How Language Models Use Long Contexts',
      authors: 'Liu et al.',
      year: 2023,
      domain: 'ml_nlp',
      field: 'ML and NLP',
      type: 'llm_evaluation',
      rq: 'Do LLMs degrade when relevant information is placed in the middle of long input contexts?',
      counts: { datasets: 2, rqs: 3, leaves: 4 },
    },
    {
      root: 'How LMs use long contexts',
      question: 'Understanding how language models utilize long input contexts',
      rqs: [
        { label: 'RQ1', desc: 'Position effects',
          question: 'How does the position of relevant information within long input contexts affect language model performance?',
          leaves: [
            { label: 'Multi-doc QA', metric: 'U-shaped acc.',
              task: 'Evaluate multi-document question answering performance with varying positions of relevant information.',
              dataset: 'NaturalQuestions-Open',
              method: 'GPT-3.5-Turbo, Claude-1.3, MPT-30B-Instruct, LongChat-13B',
              measure: 'Accuracy',
              source: 'Fig. 5 · Table 1 · Sec. 2.3' },
          ]},
        { label: 'RQ2', desc: 'Retrieval ability',
          question: 'To what extent can language models retrieve information from their input contexts?',
          leaves: [
            { label: 'Synthetic K/V', metric: 'U-shaped acc.',
              task: 'Conduct a synthetic key-value retrieval task to assess retrieval performance.',
              dataset: 'Synthetic JSON key-value pairs',
              method: 'Claude-1.3, GPT-3.5-Turbo, MPT-30B-Instruct, LongChat-13B',
              measure: 'Accuracy',
              source: 'Fig. 7 · Sec. 3.2' },
          ]},
        { label: 'RQ3', desc: 'Robustness factors',
          question: 'What factors contribute to the robustness of language models in utilizing long input contexts?',
          leaves: [
            { label: 'Architecture', metric: 'enc-dec wins',
              task: 'Analyze the effect of model architecture on performance with long contexts.',
              dataset: 'Various language models',
              method: 'Flan-T5-XXL, Flan-UL2',
              measure: 'Accuracy',
              source: 'Fig. 8 · Sec. 4.1' },
            { label: 'Query-aware', metric: 'helps K/V',
              task: 'Evaluate the impact of query-aware contextualization on retrieval tasks.',
              dataset: 'Synthetic key-value pairs',
              method: 'GPT-3.5-Turbo, Claude-1.3',
              measure: 'Accuracy',
              source: 'Fig. 9 · Sec. 4.2' },
          ]},
      ],
    },
`You are a research agent. Conduct research and experiment about the question: "Do LLMs degrade when relevant information is placed in the middle of long input contexts?"

You have access to the following resources:

Models:
- gpt-3.5-turbo-0613 and claude-1.3 via API
- Load with HuggingFace: meta-llama/MPT-30B-Instruct
- Load with HuggingFace: meta-llama/LongChat-13B-16K
- Computational budget: 1000 API calls per model

Datasets:
- NaturalQuestions-Open: A dataset containing historical queries issued to the Google search engine, with human-annotated answers extracted from Wikipedia.
  Loading code:
    from datasets import load_dataset
    dataset = load_dataset("natural_questions", split="train")
- A synthetic dataset consisting of key-value pairs formatted as JSON, where keys and values are unique randomly-generated UUIDs.

Experimental constraints:
- Do NOT use web search
- Run FULL end-to-end experiments

Please design and execute experiments to investigate this research question. Document your experimental plan, run end-to-end experiments, and provide conclusions at different levels of detail.`,
`## Experimental Design

1. **Multi-Document Question Answering (MDQA)**
   - **Procedure**: 
     - Input consists of a question and \`k\` documents (where \`k\` can be 10, 20, or 30). Each document is a chunk of at most 100 tokens from Wikipedia.
     - The relevant document containing the answer is placed at different positions (beginning, middle, end) within the input context.
     - For each query, retrieve \`k-1\` distractor documents that do not contain the answer using a retrieval system fine-tuned on MS-MARCO.
     - Use the following configurations for \`k\`: 10, 20, and 30 documents.
   - **What to Record**: 
     - Accuracy of the model's predictions, specifically whether the correct answer appears in the output.
   - **Correspondence**: 
     - Results are illustrated in Figure 5 and summarized in Table 1.

2. **Synthetic Key-Value Retrieval Task**
   - **Procedure**: 
     - Input consists of a JSON object with \`k\` key-value pairs (where \`k\` can be 75, 140, or 300). Each key and value is a unique randomly-generated UUID.
     - The relevant key is placed at different positions within the JSON object.
     - For each configuration, evaluate the model's ability to return the value associated with a specified key.
   - **What to Record**: 
     - Accuracy of the model's predictions, specifically whether the correct value appears in the output.
   - **Correspondence**: 
     - Results are illustrated in Figure 7.

3. **Model Architecture Comparison**
   - **Procedure**: 
     - Compare the performance of decoder-only models (e.g., GPT-3.5-Turbo, MPT-30B-Instruct) against encoder-decoder models (e.g., Flan-T5-XXL, Flan-UL2) on long input sequences.
     - Use the same input context length as in the MDQA task, varying the position of relevant information.
   - **What to Record**: 
     - Accuracy of the models across different positions of relevant information.
   - **Correspondence**: 
     - Results are illustrated in Figure 8.

4. **Query-Aware Contextualization**
   - **Procedure**: 
     - Implement query-aware contextualization by placing the query before and after the documents in the input context.
     - Evaluate the performance of models on the synthetic key-value retrieval task with and without query-aware contextualization.
   - **What to Record**: 
     - Accuracy of the models on the key-value retrieval task.
   - **Correspondence**: 
     - Results are illustrated in Figure 9.

## Evaluation Details

- **Metrics**: 
  - Accuracy is defined as the percentage of correct answers returned by the model. 
  - For multi-document QA, accuracy is calculated as:
    \\[
    \\text{Accuracy} = \\frac{\\text{Number of Correct Answers}}{\\text{Total Questions}} \\times 100
    \\]
  - For key-value retrieval, accuracy is similarly calculated based on the number of correct values returned.

- **Normalization/Pre-processing**: 
  - Ensure that the model outputs are stripped of any extraneous text and only the predicted answers are considered for scoring.

- **Aggregation Strategy**: 
  - Calculate per-sample accuracy for each model and condition, then average these to obtain per-condition accuracy, and finally compute overall accuracy across all conditions.

## Implementation Notes

- **Key Pitfalls**: 
  - Ensure that the distractor documents are truly irrelevant to avoid misleading performance metrics.
  - Be cautious of the model's context length limitations; ensure that the input does not exceed the maximum token limit for each model.

- **Prompt Templates**: 
  - Use the following prompt template for the multi-document QA task:
    \`\`\`
    Write a high-quality answer for the given question using only the provided search results (some of which might be irrelevant).
    Document [1]: ...
    Document [2]: ...
    ...
    Question: {question}
    Answer:
    \`\`\`

- **Order of Operations**: 
  - For each experiment, ensure that the input context is constructed correctly before passing it to the model.
  - Record outputs immediately after model inference to avoid any discrepancies in results due to changes in input or model state.`);

  // ---------- MACE ----------
  const mace = makePaper(
    {
      id: 'mace_potential',
      title: 'MACE',
      longTitle: 'MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields',
      authors: 'Batatia et al.',
      year: 2022,
      domain: 'materials',
      field: 'Materials',
      type: 'novel_architecture',
      rq: 'Does higher-body-order equivariant message passing improve accuracy and data efficiency for ML interatomic potentials?',
      counts: { datasets: 2, rqs: 3, leaves: 3 },
    },
    {
      root: 'Higher-order equivariant force fields',
      question: 'Development of fast and accurate force fields using higher order equivariant message passing neural networks.',
      rqs: [
        { label: 'RQ1', desc: 'Efficiency',
          question: 'How does the MACE architecture improve the efficiency of message passing in neural networks?',
          leaves: [
            { label: '3BPA benchmark', metric: '2 layers',
              task: 'Comparison of MACE with traditional MPNNs on benchmark tasks.',
              dataset: '3BPA benchmark dataset',
              method: 'MACE architecture with higher order messages',
              measure: 'Root Mean Square Error (RMSE) on energies and forces',
              source: 'Fig. 1 · Table 2 · Sec. 5.1' },
          ]},
        { label: 'RQ2', desc: 'Data efficiency',
          question: 'What are the effects of higher order messages on the learning curves of MACE?',
          leaves: [
            { label: 'rMD17 learning curve', metric: 'steeper ν',
              task: 'Analysis of learning curves for MACE with varying correlation orders.',
              dataset: 'rMD17 dataset',
              method: 'MACE with different correlation orders (ν)',
              measure: 'Learning curve steepness, RMSE on training data',
              source: 'Fig. 2 · Sec. 5.1' },
          ]},
        { label: 'RQ3', desc: 'Accuracy vs SOTA',
          question: 'How does MACE perform in terms of accuracy and computational cost compared to existing models?',
          leaves: [
            { label: 'vs BOTNet / NequIP', metric: 'SOTA + fast',
              task: 'Benchmarking MACE against other models on the rMD17 and 3BPA datasets.',
              dataset: 'rMD17 dataset, 3BPA dataset',
              method: 'MACE with L = 0, L = 1, L = 2',
              measure: 'Mean Absolute Error (MAE) on energies and forces, training time',
              source: 'Fig. 3 · Table 1, Table 2 · Sec. 5.3' },
          ]},
      ],
    },
`You are a research agent. Conduct research and experiment about the question: "Does higher-body-order equivariant message passing improve accuracy and data efficiency for ML interatomic potentials?"

You have access to the following resources:

Models:
- MACE via API
- Load with HuggingFace: mace-mp/MACE-MP-0
- Computational budget: 10000 API calls per model

Datasets:
- rMD17 dataset: Contains molecular dynamics trajectories of small organic molecules.
  Loading code:
    from pymatgen import MPRester
    mpr = MPRester("YOUR_API_KEY")
    data = mpr.query({"task_id": {"$in": ["rMD17"]}}, ["structure", "energy", "forces"])
- 3BPA dataset: DFT train test splits of a flexible drug-like organic molecule.
  Loading code:
    from pymatgen import MPRester
    mpr = MPRester("YOUR_API_KEY")
    data = mpr.query({"task_id": {"$in": ["3BPA"]}}, ["structure", "energy", "forces"])

Experimental constraints:
- Do NOT use web search
- Run FULL end-to-end experiments

Please design and execute experiments to investigate this research question. Document your experimental plan, run end-to-end experiments, and provide conclusions at different levels of detail.`,
`## Experimental Design

1. **Task 1: Benchmarking MACE on 3BPA Dataset**
   - **Procedure**: Train MACE models with L = 0, L = 1, and L = 2 on the 3BPA dataset. Use 500 configurations for training (450 for training and 50 for validation). The models should be trained with a radial cutoff of 5 Å.
   - **Calculation Type**: Training and validation of ML interatomic potentials.
   - **Exchange-Correlation Functional**: [uncertain].
   - **Pseudopotentials**: [uncertain].
   - **What to Record**: Mean Absolute Error (MAE) on energies and forces, training time.
   - **Correspondence**: Figure 1, Table 2, Section 5.3.

2. **Task 2: Learning Curve Analysis on rMD17 Dataset**
   - **Procedure**: Train MACE models with varying correlation orders (ν = 1, 2, 3) on the rMD17 dataset. Use 1000 configurations (950 for training and 50 for validation). The models should be trained with a radial cutoff of 5 Å.
   - **Calculation Type**: Training and validation of ML interatomic potentials.
   - **What to Record**: Learning curve steepness, RMSE on training data.
   - **Correspondence**: Figure 2, Section 5.1.

3. **Task 3: Extrapolation Performance on 3BPA Dataset**
   - **Procedure**: Evaluate MACE models trained on the 3BPA dataset at different temperatures (300 K, 600 K, 1200 K) and on dihedral slices. Use the same training configurations as in Task 1.
   - **Calculation Type**: Testing of ML interatomic potentials.
   - **What to Record**: RMSE on energies and forces for extrapolation tasks.
   - **Correspondence**: Table 2, Section 5.3.

4. **Task 4: Benchmarking MACE on AcAc Dataset**
   - **Procedure**: Train MACE models on the AcAc dataset with 500 configurations (450 for training and 50 for validation). Use a radial cutoff of 5 Å.
   - **Calculation Type**: Training and validation of ML interatomic potentials.
   - **What to Record**: RMSE on energies and forces at 300 K and 600 K.
   - **Correspondence**: Table 3, Section 5.3.

## Evaluation Details

- **Metrics Definitions**:
  - **MAE**: Mean Absolute Error calculated as \\( \\text{MAE} = \\frac{1}{N} \\sum_{i=1}^{N} |E_i - \\hat{E}_i| \\) for energies and \\( \\text{MAE} = \\frac{1}{N} \\sum_{i=1}^{N} |F_i - \\hat{F}_i| \\) for forces, where \\( E_i \\) and \\( F_i \\) are the true values, and \\( \\hat{E}_i \\) and \\( \\hat{F}_i \\) are the predicted values.
  - **Learning Curve Steepness**: Analyzed by fitting a power law to the log-log plot of predictive error as a function of dataset size.

- **Post-Processing**:
  - For learning curves, average the RMSE over multiple runs to obtain stable estimates.
  - Ensure k-point convergence for DFT calculations if applicable, using a grid of [uncertain] points.
  - Apply a smearing technique with a width of [uncertain] eV for electronic structure calculations.

- **Aggregation Strategy**:
  - Compute metrics per structure, then average over all structures to obtain per-composition metrics, and finally aggregate to overall metrics.

## Implementation Notes

- **Key Pitfalls**:
  - Ensure that the radial cutoff is consistently set to 5 Å across all models to avoid discrepancies in performance.
  - Monitor convergence thresholds for training, particularly for the learning rate and batch size, to prevent overfitting.
  - Be aware of potential issues with extrapolation capabilities, especially when testing on configurations far from the training data.

- **Input File Conventions**:
  - Use the specified format for MACE input files, ensuring that all parameters are correctly defined as per the training details in Appendix A.5.
  - Implement a restart strategy to save and resume training if necessary, particularly for long training sessions.

- **Order of Operations**:
  - Train models on the training set before evaluating on the validation set.
  - Validate models after each epoch to monitor performance and adjust hyperparameters as needed.`);

  // ---------- Bundle ----------
  const papers = [cgcnn, dnabert2, cot, litm, mace];

  window.P2B_DATA = {
    papers,
    install: {
      pip:  'pip install git+https://github.com/cal2020/Paper2Bench.git',
      pipa: 'pip install -e ".[dev]"',
    },
    cli: {
      run: 'paper2bench run --pdf paper.pdf --research-question "Does the stated method improve the primary metric?" --task-id my_task --runtime-config examples/runtime.local.yaml',
      download:  'paper2bench download "Paper title" --task-id my_task -o ./papers/',
      parse:     'paper2bench parse paper.pdf -o tree.json',
      classify:  'paper2bench classify --pdf paper.pdf',
      extract:   'paper2bench extract --pdf paper.pdf --research-question "Does X improve Y?" --task-id my_task -o config.yaml',
      render:    'paper2bench render --config task.yaml -o instruction.txt',
      plan:      'paper2bench plan --instruction instruction.txt --pdf paper.pdf -o instruction_gt.txt',
      verify:    'paper2bench verify --instruction-gt gt.txt --pdf paper.pdf',
    },
    // Default "current paper" for the landing page = CGCNN. The detail page
    // overrides this from the ?paper=<id> URL parameter before mount.
    current: cgcnn,
  };

  // Lookup helper used by example.html. An unknown id finds nothing, so the
  // page can say so instead of showing a different paper.
  window.P2B_findPaper = (id) => papers.find((p) => p.id === id);

})();
