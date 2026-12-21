# How to explain a Metal code change

Name the change where the reader sees the result. Put the original identifier in the margin with a link to the test.

## Can the reader follow the article without a key?

1. Use the question we tested as the heading. Start the answer with the result.
2. Name each setup by what changed from the same baseline. Include earlier changes that still apply.
3. Repeat that description in the figure, table and caption. Give the unit and the comparison there.
4. Keep the test, setup and run together in the evidence note. A letter alone can refer to several tests.
5. Cover the margin. Read the caption on its own. Can you identify the change, the comparison and the reason for the decision?

## How to read the weights in the [experiment log](../paper/experiment-log/index.html)

Turbo combines GPU programs with settings for a small model that proposes tokens. The output layer scores the possible next tokens. Attention helps the model select information from earlier tokens.

Write the setup name first. Read `+` as “with”. The letter *W* stands for weights. The subscript identifies the weights. The superscript gives the number of bits per weight.

Use `orig` for the weights in the original release. Keep `O` for the output of attention. The vocabulary head is a separate output layer. A single `o` could refer to either “original” or “output”.

| Short form | Meaning | Record for 25 November |
| --- | --- | --- |
| Turbo + *W*<sub>orig</sub> | Keep the original weights. | A · `bf16` |
| Turbo + *W*<sub>head</sub><sup>8b</sup> | Use eight bits for the vocabulary head. | B · `head_only` |
| Turbo + *W*<sub>head</sub><sup>8b</sup> + *W*<sub>QVGO</sub><sup>8b</sup> | Use eight bits for the head and four attention projections. | C · `head_qvgo` |

The four letters identify the query (Q), value (V), gate (G) and attention output (O). The [conversion code](../../bench/inkling-bench/scripts/run_turbo_gates.py#L41-L87) leaves the key weights at 16 bits. All other weights keep their original formats. The lower labels name the weights. They do not specify the order of matrix operations.

Put the short form and its meaning in the same table. Repeat every change that still applies. Add the test date to the caption. The [first Turbo comparison](../paper/experiment-log/part-1.html#turbo) and the [repeat comparison](../paper/experiment-log/part-2.html#same-prompts) use the same notation with different measurements.

## How to name a test

| What the reader sees | What the margin links to |
| --- | --- |
| [Could two calculations share the same input?](../paper/experiment-log/part-1.html#shared-input) | [Experiment 05](../../experiments/05-fused-gate-up-projections/README.md) · three versions |
| Both calculations used the same input values in one loop. | [One of the three versions](../../bench/inkling-bench/inkling_bench/fused_projection.metal#L63-L72) · `shared_input` |
| The original list of 65,536 tokens and the frequency list of 49,152 tokens | [Software version test](../paper/m3max-ceilings-and-shortlists.md) · A and B |
| Did both lists produce the same tokens when the model chose the highest score each time? | [Output test](../../experiments/15-upstream-and-drafter-audit/README.md) · `F3(a)` |

## How to tell the story

1. State what we knew at the start of the test.
2. Explain the expected benefit.
3. Show one calculation with numbers that the reader can check.
4. Compare the code before and after the change. Identify pseudocode.
5. Give the measurements, units and separate quality results.
6. State the decision and the requirement that determined it.
7. Explain why we chose the next test.

**Example from the four-prompt comparison**

Inkling-2-Mini averaged 105.98 tokens per second on four prompts. That rate excludes the time to read the prompts. With that time included, the average fell to 81.57 tokens per second.

The model chose the highest score at each step. We used eight bits for the output layer and four groups of attention weights. We kept the weights for attention keys at 16 bits.

**Margin** · [Four-prompt comparison, Experiment 10](../../experiments/10-unified-single-stream-baseline/run_unified_bench.py#L641-L648) · `turbo_cand_c_qvgo8`. The [code](../../bench/inkling-bench/scripts/run_turbo_gates.py#L79-L87) changes the query, value, gate and output weights in each attention layer.

**Why the test matters** · The [first Turbo test](../../experiments/06-turbo-megamoe-qvgo8/README.md) gave 105.45 tokens per second. The [later comparison](../paper/chasing-100-tps-on-metal.md) supplied the two figures above. Both records call the setup C.

## Authors and examples

I used [Hacker News Search](https://hn.algolia.com/) to find authors and checked two examples per author. Each HN link opens a related discussion or submission. The hardware results apply to the authors’ tests.

- **Julia Evans** · [Confusing explanations](https://jvns.ca/blog/confusing-explanations/) and [examples from real code](https://jvns.ca/blog/2021/07/08/writing-great-examples/) · [HN](https://news.ycombinator.com/item?id=28254630)\
  Start with the real code. Remove details until only the relevant operation remains. Give a reader that example before you explain the general rule.

## How does one experiment lead to the next?

[Linear Experiment Improvement Documents](t3-thread://v2/e0abb84a-2bf3-41bd-8f05-4cd41195104a/887408dd-01d0-401d-99db-6e5b46a02342) proposes a chronological account of Experiments 01–15. Use the experiment number for order. Give each test its own baseline and unit. A shorter check can still give fewer tokens per second.

- **Philip Botros** · [Matrix multiplication](https://philipbotros.github.io/2026/08/11/matmul-worklog.html) and [communication between GPUs](https://philipbotros.github.io/2026/11/18/all-reduce-by-hand.html#2-copy-paths-and-a-detour-through-pcie) · [HN](https://news.ycombinator.com/item?id=49311805)\
  Read steps 4 to 6. He adds a second buffer, increases the tile size, then removes the second buffer. The reason for removal makes sense only after the tile changes.
- **Aras Pranckevičius** · [Float Compression 6](https://aras-p.info/blog/2023/02/18/Float-Compression-6-Filtering-Optimization/) and [Float Compression 7](https://aras-p.info/blog/2023/03/01/Float-Compression-7-More-Filtering-Optimization/#a-tiny-accidental-thing-can-prevent-future-things) · [HN](https://news.ycombinator.com/item?id=34991221)\
  He returns to a disappointing result. Moving `prev = 0` inside a loop lets each byte stream start independently. The two locations of one line explain the new design.

**Why we repeated the test** · The [test notes](../reports/why-inkling-mlx-throughput-improved-thread.md#run-19) record a problem. The fastest version varied, so we gave the same program two labels. On short code, the two controls differed by 7.87%. We repeated the test on AC power. The difference fell to 2.03%. The tests do not isolate the effect of the power source.

The first proposal was to train the small model that suggests tokens. The next request kept the investigation on the GPU. We [tested Turbo](../../experiments/06-turbo-megamoe-qvgo8/README.md) next. We [tested the training proposal](../../experiments/14-dflash2-drafter-alignment/README.md) much later. Distinguish the proposed next test from the test that came next.

## What does one number mean?

- **Joe Barrow** · [The roofline model](https://jbarrow.ai/2026-07-13-roofline-model/) and [speculative decoding](https://jbarrow.ai/2026-10-08-why-is-speculative-decoding-fast/) · [HN](https://news.ycombinator.com/item?id=50152539)\
  Count the eight input numbers in his matrix and vector. He uses that count to explain the graph. Then follow one token that the target replaces. Both examples give the reader something to check.
- **Kalid Azad** · [Matrix multiplication](https://betterexplained.com/articles/matrix-multiplication/) and [linear algebra](https://betterexplained.com/articles/linear-algebra-guide/) · [HN](https://news.ycombinator.com/item?id=24860688)\
  A row can describe a calculation. Name the quantity that the row calculates. Label the inputs before you introduce symbols.
- **Eli Bendersky** · [Matrix multiplication](https://eli.thegreenplace.net/2015/visualizing-matrix-multiplication-as-a-linear-combination/) and [linear regression](https://eli.thegreenplace.net/2016/linear-regression/) · [HN](https://news.ycombinator.com/item?id=9373160)\
  Read the same product by columns, then by rows. For our expert calculation, keep one token fixed and change the row of weights.
- **Jay Alammar** · [Self-attention](https://jalammar.github.io/illustrated-transformer/#self-attention-in-detail) and [GPT-2 at inference](https://jalammar.github.io/illustrated-gpt2/#evaluation-time-processing-one-token-at-a-time) · [HN](https://news.ycombinator.com/item?id=46357675)\
  Follow one word through the calculations. Find its row again when the full matrix appears.

## What changed in the code?

- **Alex Chi Z.** · [Decode Matvec](https://skyzh.github.io/tiny-llm/week2-03-decode-matvec.html#task-1-write-the-decode-matvec) and [Fused Kernels](https://skyzh.github.io/tiny-llm/week2-05-fused-model-kernels.html#why-one-kernel-beats-several-operations) · [HN](https://news.ycombinator.com/item?id=43820022)\
  Start at `0x7620`. Four equations show how division removes the need to shift each weight. Day 5 explains why correct output alone cannot prove which kernel ran. Both chapters carry a draft mark.
- **Jay Mody** · [GPT in NumPy](https://jaykmody.com/blog/gpt-from-scratch/#projection-to-vocab) and [speculative sampling](https://jaykmody.com/blog/speculative-sampling/#speculative-sampling) · [HN](https://news.ycombinator.com/item?id=34726115)\
  Put the input and output dimensions beside the code. Show one draft that the target accepts in full. Then show where it stops on a second draft.
- **Simon Boehm** · [GPU memory access](https://siboehm.com/articles/22/CUDA-MMM#kernel-2-global-memory-coalescing) and [CPU cache use](https://siboehm.com/articles/22/Fast-MMM-on-CPU#cache-aware-implementation) · [HN](https://news.ycombinator.com/item?id=34256392)\
  Compare kernels 1 and 2. Keep the matrix fixed. Change which output each thread computes. The reader can see why adjacent threads now read adjacent values.
- **Amanzhol Salykov** · [CPU registers](https://salykova.github.io/matmul-cpu#5-kernel) and [GPU memory layout](https://salykova.github.io/sgemm-gpu#3-memory-layout) · [HN](https://news.ycombinator.com/item?id=40870345)\
  Count the registers that hold the partial sums and inputs. This explains why a larger tile can cost more. Our timings alone cannot prove that cause.
- **Sergey Slotin** · [Matrix multiplication](https://en.algorithmica.org/hpc/algorithms/matmul/) and [cache associativity](https://en.algorithmica.org/hpc/cpu-cache/associativity/) · [HN](https://news.ycombinator.com/item?id=33427349)\
  Match each index in the equation to one loop. Compare his two loops with steps of 256 and 257. Which difference in the code could explain the difference in time?

## Why did we keep or reject it?

- **Ben Hoyt** · [One billion rows, solution 2](https://benhoyt.com/writings/go-1brc/#solution-2-map-with-pointer-values) and [word counts](https://benhoyt.com/writings/count-words/) · [HN](https://news.ycombinator.com/item?id=39578501)\
  The profile separates the cost of a lookup from the cost of an assignment. For a station already in the map, his change removes the second map operation. Then he times the whole program.
- **Horace He** · [Matrix shapes](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications) and [predictable inputs](https://www.thonking.ai/p/strangely-matrix-multiplications) · [HN](https://news.ycombinator.com/item?id=42055616)\
  A speed gain disappears. He tests the same multiplication with zeros and with random inputs. Show what happened when we ran one program under two control labels.
- **Fabian Giesen** · [The basic rasterizer](https://fgiesen.wordpress.com/2013/02/10/optimizing-the-basic-rasterizer/) and [The Reckoning](https://fgiesen.wordpress.com/2013/03/10/optimizing-software-occlusion-culling-the-reckoning/) · [HN](https://news.ycombinator.com/item?id=5364703)\
  Find “What-if machine”. He switches off the feature and tests a version with only the surrounding changes. Use this test before you credit one change in a group.
- **Fergus Finn** · [The cost of speculation](https://fergusfinn.com/blog/economics-of-speculative-decoding/#the-expert-tax) and [one CUDA launch](https://fergusfinn.com/blog/what-happens-when-you-run-a-gpu-kernel/) · [HN](https://news.ycombinator.com/item?id=48449036)\
  Two tokens can use different experts. Show the expert numbers for each token before you count distinct experts. Keep the assumptions for a forecast beside its result.

## Which diagram would help?

- **Chris Olah** · [LSTM steps](https://colah.github.io/posts/2015-08-Understanding-LSTMs/#step-by-step-lstm-walk-through) and [attention with Shan Carter](https://distill.pub/2016/augmented-rnns/#attentional-interfaces) · [HN](https://news.ycombinator.com/item?id=15945609)\
  [Olah explains why he drew successive steps](https://news.ycombinator.com/item?id=15960889). For D-Cut, show the proposal, the target choice and the next round in reading order.
- **Amit Patel** · [A* search](https://www.redblobgames.com/pathfinding/a-star/introduction.html#breadth-first-search) and [its implementation](https://www.redblobgames.com/pathfinding/a-star/implementation.html#python) · [HN](https://news.ycombinator.com/item?id=8059237)\
  Keep the same map as the rule changes. Draw the same draft tree twice. Mark the branch that the cutoff hides.
- **Bartosz Ciechanowski** · [Floating-point spacing](https://ciechanow.ski/exposing-floating-point/#discrete-space) and [light position](https://ciechanow.ski/lights-and-shadows/#position) · [HN](https://news.ycombinator.com/item?id=47908139)\
  Vary one quantity while the rest of the picture stays fixed. For Part III, mark the actual score gap against one local bf16 step.

## Two useful objections from readers

[Readers disagreed](https://news.ycombinator.com/item?id=37655094) about Basil Hosmer’s [matrix cube](https://pytorch.org/blog/inside-the-matrix/#2a-dot-product). Some found the third dimension helpful. Others lost track of the individual numbers. Start with one result that readers can verify on paper. Use a larger view to show where the same operation repeats.

[One reader wanted more reasons for the code changes](https://news.ycombinator.com/item?id=43741261). Alex Armbruster shows [what padding costs](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html#padding) before he rearranges the data. State the cost that made the previous solution unsuitable.

## Where this helps in our series

- [Part I](../paper/chasing-100-tps-on-metal.md) · [Experiment 05](../../experiments/05-fused-gate-up-projections/README.md). Version `0.21.3` called `run_qmv` separately for `up` and `gate`. In `shared_input`, the [Metal loop](../../bench/inkling-bench/inkling_bench/fused_projection.metal#L63-L72) passes `values` to both updates. The weights and sums differ. Each prompt had to save at least 3% of the median time at eight rows in the same session. No session passed. The [AC power test](../../experiments/05-fused-gate-up-projections/runs/fused_projections_m3max_ac.json) contains the medians and source hashes.
- [Part II](../paper/m3max-turbo-v2-v3.md) · In 19 of 82 greedy chat rounds, D-Cut hid the branch the target chose. The target still supplied that token. All 19 replays without the cut returned more tokens. Mark where each round ends.
- [Part III](../paper/m3max-ceilings-and-shortlists.md) · Put the memo and TCP examples together. The full vocabulary agreed with the new list on the memo and the old list on TCP. Agreement alone cannot tell us which answer was better.
