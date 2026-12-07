# Declaration of the use of an LLM

## The tool

Claude (Anthropic), mainly model Claude Opus 5.5.
ChatGPT (OpenAI), mainly model Astra 6.2.

## In short

I chose the topic, formulated the research question, and developed the initial proposal from a pattern I had identified in my earlier work. I then used LLMs to discuss my ideas and refine how to test them. I decided which experiments to pursue and ran the training and scoring notebooks on the GPUs. Under my direction, Claude wrote the project-specific code, analysed the result files, and prepared the first drafts of the technical documentation.

## Who did what

| Part | I did | The LLM did |
|---|---|---|
| Topic and question | I chose the topic and formulated the research question about using SOCK for next-day Value-at-Risk. My earlier pilot work identified the original problem: actual losses exceeded the model’s day-one 5% risk threshold too often. | Claude reviewed my brief and reproduced the observation using separate code and data. |
| Reading | I read the SOCK paper and reviewed the authors’ public code. I used an LLM to explore implementation details in more depth. | The LLM cross-checked the paper against the public code, explained differences such as the choice of data augmentation, and consulted the GPU service documentation when setup questions arose. |
| Plan and rules | I proposed the initial plan and the ideas behind the three approaches to reducing memorisation. I chose the number of runs, expanded the baseline to six datasets, and narrowed the later rounds. I decided to test those approaches before trying early stopping and requested a further round to see whether a wider model input would sharpen the forecasts. | The LLM reviewed the plan, suggested corrections, and helped turn my three ideas into specific model variants. It helped develop the eight diagnostic checks and select reference methods. It did most of the work defining the decision rules and numerical pass criteria used in each round. |
| Code | I worked with Claude on the project-specific code, specifying what the experiments should test, which comparisons I needed, and how I wanted to read the results. I ran the training and scoring code through the notebooks. | Claude wrote most of the code used to reproduce the paper’s method. We developed the remaining scripts together, with Claude writing, structuring, commenting, and documenting code in `src/` and `analysis/`. It wrote most of the launcher notebooks, particularly the code that printed progress, warnings, and labelled result tables so I could follow each run and compare models. |
| GPU runs | I used the machines, launched the runs, managed stops and restarts, and transferred the result files. | The LLM helped diagnose execution errors and suggested fixes that I applied on the GPUs. |
| Analysis | I led the interpretation of the results. I assessed what the comparisons meant for the research question and decided which findings warranted another experiment. For example, the gap between training and test performance led me to pursue the memorisation question. | Claude performed most of the numerical work on the result files I supplied. It calculated the metrics, recomputed key scores from the saved forecasts, and helped me check interpretations against the results. |
| Repository documentation | I decided how to organise the repository and what the documentation needed to explain. | Claude drafted `README.md`, `SCORING.md`, and this declaration. |
| Report and slides | I supplied the first draft of the report. For the slides, I provided the material, the story I wanted to tell, and the figures I wanted to show. | Claude developed a revised report from my draft, helped organise the methods and results, edited the language, and formatted the report in LaTeX. It created the presentation using the material, narrative, and figure choices I supplied. |

## How the LLM's work was kept in check

- **Same training as the authors.** The training script gives the same loss as the authors' public script to 8 digits.
  This was repeated after every change.
- **Rules before results.** Every pass mark was written into `SCORING.md` before the runs it judges, and the file that
  came back from the GPU was compared with the one written before (same checksum).
- **Choosing and judging on different years.** Changed versions were chosen on 2017 to 2018. The years 2019 to 2024 were
  looked at once, for the final version.
- **Three seeds.** A statement about a market counts only if all three seeds agree.
- **Tests before use.** Every notebook began with a short test on the GPU.
- **Numbers recomputed.** The key numbers of every result file were recomputed from the saved day-by-day lines.
- **A bias check on every answer.** The LLM had to say with every suggestion whether it
  came from the evidence or from what it had seen of my earlier work and to explain what evidence supported it and flag assumptions or other potential sources of bias.

