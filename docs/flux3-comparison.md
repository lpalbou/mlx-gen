# FLUX.3 Image Klein Comparison

This page compares FLUX.3 Image Klein with three other text-to-image models that MLX-Gen runs:
FLUX.2 Klein 9B, Z-Image Turbo and Qwen Image 2512 with its Lightning adapter. For edits it compares
FLUX.3 Image Klein with FLUX.2 Klein 9B and with Qwen Image Edit 2511 and its Lightning adapter. Each
model runs from its 8-bit package: the other models at their 4-step or 9-step setting, FLUX.3 Image
Klein at its default of 16 steps, and also at 8 and 4 steps against itself. The page gives the
verdicts of a rule fixed in advance, the scores by dimension, by prompt, by edit task and by step
count with the pictures side by side, the time and peak memory of the runs, and the captions, edit
sources, required elements and per-picture scores you need to run the comparison again or to apply
its method to your own prompts.
For commands and prompting see [FLUX.3 Image Klein](flux3.md); for what each package stores see
[FLUX.3 Image Klein Quantization](flux3-quantization.md); for picks by memory see
[Model recommendations](recommendations.md); for the Lightning adapters see [LoRA](lora.md).

Every run uses mlx-gen 0.41.0 and MLX 0.32.5 on an Apple M5 Max with 128 GB of unified memory.
Text-to-image pictures are `1024x1024`, and the edit sources are `768x512`. Every prompt and every
edit task runs at seeds 101, 202, 303 and 404. Sizes are in GB (10^9 bytes).

## Summary

On this suite the four models make pictures of comparable quality: most prompts come out right from
each of them, and the measured differences are narrow. The choice between them rests as much on
time and memory as on the scores.

| Configuration | Steps | Time for one picture | Peak memory | What the scores say |
| --- | ---: | ---: | ---: | --- |
| FLUX.3 Klein | 16 | 57 s | 23.1 GB | the setting every row below is compared with |
| FLUX.3 Klein | 8 | 30 s | 23.7 GB | no difference from 16 steps passes the rule on any dimension; the largest gap is on counting (0.88 against 0.96) |
| FLUX.3 Klein | 4 | 18 s | 23.6 GB | a draft setting: lower than 16 steps on 11 of the 14 prompts, with about twice the artefacts |
| FLUX.2 Klein 9B | 4 | 28 s | 30.3 GB | FLUX.3 Klein at 16 steps is better at counting, and at text rendering at the limit of the rule; no clear difference on the five other dimensions and on editing |
| Z-Image Turbo | 9 | 58 s | 24.2 GB | FLUX.3 Klein at 16 steps is better at dense and unusual scenes, at the limit of the rule; no clear difference on the six other dimensions |
| Qwen Image 2512 + Lightning | 4 | 50 s | 47.0 GB | no clear difference from FLUX.3 Klein at 16 steps on any dimension |

Time and peak memory are for one `1024x1024` picture generated in its own process, model load
included: the median of three runs made in one series (see [By Cost](#by-cost)). Times on this
machine change from one series of runs to another, so compare the rows with each other.

- **Choosing.** Start from the memory and time columns. The scores separate the models only on
  counting (against FLUX.2 Klein 9B) and, narrowly, on text rendering (against FLUX.2 Klein 9B)
  and on dense and unusual scenes (against Z-Image Turbo).

- **Quality.** A difference counts as a verdict only when it passes a rule fixed in advance (see
  [How A Verdict Is Reached](#how-a-verdict-is-reached)). Under it, FLUX.3 Klein at 16 steps is
  better than FLUX.2 Klein 9B at counting (mean score 0.97 against 0.76, on a scale of 0 to 1).
  Two more differences pass narrowly, "at the limit of the rule" on this page (with one pair of
  pictures fewer in favour they would not pass): text rendering against FLUX.2 Klein 9B, and dense
  and unusual scenes against Z-Image Turbo. Every other comparison shows no clear difference, including editing against
  FLUX.2 Klein 9B and against Qwen Image Edit 2511 + Lightning.
- **Where FLUX.3 Klein is lower.** No dimension meets the rule for "worse". Single prompts, which
  the rule does not test, go both ways (against FLUX.2 Klein 9B it is higher on 6 and lower on 6).
  It is lower by more than 0.10 on two: the whole-picture restyle edit E4 (0.81 against 1.00 and
  1.00) and the watch dial T07 against FLUX.2 Klein 9B (0.66 against 0.78).
- **Steps.** `--steps 8` nearly halves the time of a FLUX.3 Klein picture, and no difference from
  16 steps passes the rule. Keep 16, the default, when a caption asks for exact counts of objects,
  and use 4 steps for drafts (see [By Step Count](#by-step-count)).
- **Time.** At 8 steps a FLUX.3 Klein picture takes about as long as a FLUX.2 Klein 9B picture at
  4 steps (30 s against 28 s). At 16 steps it takes about as long as a Z-Image Turbo picture at 9
  steps (57 s against 58 s).
- **Memory.** FLUX.3 Klein peaks at 23 to 24 GB at every step count, level with Z-Image Turbo,
  against 30.3 GB for FLUX.2 Klein 9B and 47.0 GB for Qwen Image 2512 + Lightning. With
  `--low-ram` its 8-bit package peaks at 8.1 GB for a `1024x1024` picture (see
  [FLUX.3 Image Klein Quantization](flux3-quantization.md#memory-and-speed)).
- **Limits.** Two prompts stand for each dimension, at four seeds each. The 8-step and 4-step rows
  come from a second scoring of FLUX.3 Klein alone: its 16-step figures differ slightly between
  the two sets (counting 0.96 there, 0.97 against the other models), and those rows are compared
  with 16 steps only, not with the other models. The Qwen Image 2512
  row pairs the model with its Lightning 4-step adapter at `1024x1024`, a pairing this repository
  has not validated (see [Limits](#limits)).

Ways to compare:

- [By verdict](#by-verdict): what the rule concludes for each dimension and each model.
- [By dimension](#by-dimension): the mean score of each model on each dimension, and side measures.
- [By prompt](#by-prompt): each prompt's scores and its pictures side by side.
- [By edit task](#by-edit-task): each edit's scores, the area it keeps, and its pictures.
- [By step count](#by-step-count): FLUX.3 Klein at 16, 8 and 4 steps, scored together.
- [By cost](#by-cost): the time for one picture and peak memory.
- [On your own machine](#compare-on-your-own-machine): the files, the commands and the scoring
  method, for these prompts or your own.

## What Is Compared

| Name on this page | Package | Adapter | Steps | Guidance | Used for |
| --- | --- | --- | ---: | --- | --- |
| FLUX.3 Klein | `AbstractFramework/flux-3-image-klein-8bit` | none | 16 | none | text-to-image, edits |
| FLUX.2 Klein 9B | `AbstractFramework/flux.2-klein-9b-8bit` | none | 4 | 1 | text-to-image, edits |
| Z-Image Turbo | `AbstractFramework/z-image-turbo-8bit` | none | 9 | none | text-to-image |
| Qwen Image 2512 + Lightning | `AbstractFramework/qwen-image-2512-8bit` | `lightx2v/Qwen-Image-2512-Lightning:Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors`, scale 1 | 4 | 1 | text-to-image |
| Qwen Image Edit 2511 + Lightning | `AbstractFramework/qwen-image-edit-2511-8bit` | `lightx2v/Qwen-Image-Edit-2511-Lightning:Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`, scale 1 | 4 | 1 | edits |

- FLUX.2 Klein 9B, Z-Image Turbo and the two Qwen rows run at their 4-step or 9-step setting.
  FLUX.3 Klein runs at 16 steps, its default and the top of the distilled checkpoint's range of 4
  to 16; [By Step Count](#by-step-count) scores it at 8 and 4 steps as well.
- The Qwen Image 2512 row pairs the model with its Lightning 4-step adapter at `1024x1024`, a
  pairing this repository has not validated (the model's native square is `1328x1328`). Its
  whole-picture and artefact figures describe that configuration.
- Every model receives the same full scene caption. For edits, FLUX.3 Klein receives a caption that
  describes the whole result and names the references `<ref_image_0>` and `<ref_image_1>`; the two
  other models receive an instruction.
- The edit sources come from Z-Image Turbo 8-bit at 9 steps and `768x512` (S1 and S3 at seed 101,
  S2 at seed 202). Z-Image Turbo is not in the edit comparison.
- No edit command passes a size: FLUX.3 Klein and FLUX.2 Klein 9B return `768x512`, and Qwen Image
  Edit 2511 returns `1248x832`.

The suite: seven dimensions of two prompts each, and six edit tasks. Each prompt links to its
caption file.

| Dimension | Prompts | What they ask |
| --- | --- | --- |
| composition | [T01](assets/flux3/comparison/prompts/T01.txt), [T05](assets/flux3/comparison/prompts/T05.txt) | three objects in a left-to-right order; five spatial relations around a chair |
| text rendering | [T02](assets/flux3/comparison/prompts/T02.txt), [T03](assets/flux3/comparison/prompts/T03.txt) | two short texts on a storefront; a three-line chalkboard menu with prices |
| counting | [T04](assets/flux3/comparison/prompts/T04.txt), [T14](assets/flux3/comparison/prompts/T14.txt) | five cones, two pigeons, one bicycle; four pots, three apples, two mugs |
| realism and anatomy | [T06](assets/flux3/comparison/prompts/T06.txt), [T10](assets/flux3/comparison/prompts/T10.txt) | a beekeeper portrait; a potter's hands |
| fine detail | [T07](assets/flux3/comparison/prompts/T07.txt), [T15](assets/flux3/comparison/prompts/T15.txt) | a pocket-watch dial; a dragonfly's wings |
| illustration style | [T08](assets/flux3/comparison/prompts/T08.txt), [T09](assets/flux3/comparison/prompts/T09.txt) | a watercolour; isometric pixel art |
| dense and unusual scenes | [T11](assets/flux3/comparison/prompts/T11.txt), [T12](assets/flux3/comparison/prompts/T12.txt) | a night-market lane with nine required elements; an octopus librarian |
| editing | [E1 to E6](#by-edit-task) | recolour, add, remove, restyle the whole picture, replace a sign's text, compose two references |

## How A Verdict Is Reached

```mermaid
flowchart TD
    suite["14 captions and 6 edit tasks<br/>each with its list of required elements"]
    runs["Each model at the setting of the table above<br/>seeds 101, 202, 303 and 404"]
    pics["224 text-to-image pictures<br/>and 72 edits"]
    blind["Unlabelled, re-encoded copies<br/>in one order per judge"]
    j1["Judge 1<br/>1, 0.5 or 0 per required element"]
    j2["Judge 2<br/>1, 0.5 or 0 per required element"]
    score["Picture score: mean of its elements<br/>then mean of the two judges"]
    pairs["Pairs of the same prompt and seed<br/>FLUX.3 Klein minus the other model"]
    enough{"At least 8 pairs<br/>in the dimension?"}
    margin{"Mean margin of 0.10 or more<br/>in one direction?"}
    sign{"Sign test p of 0.10 or less<br/>with more pairs in that direction?"}
    judges{"Both judges<br/>in that direction?"}
    none["not enough data"]
    level["no clear difference"]
    verdict["better<br/>or worse by the mirror rule"]
    suite --> runs --> pics --> blind
    blind --> j1 --> score
    blind --> j2 --> score
    score --> pairs --> enough
    enough -- "no" --> none
    enough -- "yes" --> margin
    margin -- "no" --> level
    margin -- "yes" --> sign
    sign -- "no" --> level
    sign -- "yes" --> judges
    judges -- "no" --> level
    judges -- "yes" --> verdict
```

**Scoring.** Each prompt and each edit task has a written list of required elements (see
[rubric.json](assets/flux3/comparison/rubric.json)). A required element scores 1 when it is clearly
satisfied, 0.5 when it is partly satisfied (present with a wrong attribute or position, or a count
off by one) and 0 when it is absent or wrong. Requested text is transcribed character by character
and scored as 1 minus the edit distance between the transcription and the requested string,
divided by the length of the requested string; it is also read by OCR. A picture's score is the
mean of its element scores and text accuracies, from 0 to 1.

**Judges.** Two independent judges, both vision-language models, score every picture. Each judge
scores unlabelled, re-encoded copies of the pictures, in an order of its own, against the written
list, with no access to which model made a picture.

**The rule.** A verdict compares FLUX.3 Klein with one model on one dimension. Each prompt and seed
gives one pair: FLUX.3 Klein's picture score minus the other model's, with each picture score the
mean of the two judges. FLUX.3 Klein is "better" when all four conditions hold:

1. there are at least 8 pairs;
2. the mean margin is 0.10 or more;
3. an exact two-sided sign test over the pairs that are not tied gives p of 0.10 or less, with more
   pairs in favour than against; a pair is tied when its two scores differ by less than 0.05, and
   a difference of exactly 0.05 is not a tie;
4. both judges, taken separately, give a positive mean margin.

The mirror rule gives "worse". Fewer than 8 pairs gives "not enough data", and everything else is
"no clear difference". The rule was fixed before any picture was scored.

A verdict is "at the limit of the rule" when it passes with the fewest pairs that can pass: 5 in
favour, none against and 3 tied. With one pair fewer in favour, the sign test gives p = 0.125 and
the result is "no clear difference".

**Agreement between the judges.** They give the same score to 87% of the required elements
(Cohen's kappa 0.53). Where at least one of them marks a defect, they agree on 39% of the elements.
Their picture scores correlate at 0.78 (0.64 on edits).

**Side measures.** The whole-picture score is a 0 to 2 score of the picture as a whole: realism for
T06, T07 and T10, adherence to the medium for T08 and T09, overall coherence for the other prompts
(higher is better). Artefact points are the sum of four scales from 0 to 2: anatomy, geometry,
texture, and seams or banding (lower is better). A hard fault is a failure named in advance for 7
of the 14 prompts (T01, T02, T03, T05, T06, T08 and T10), counted when at least one judge marks it.

**Kept area for edits.** For every edit but the whole-picture restyle, a rectangle around the
region the edit should change is fixed on the source before any result is seen. The kept area is
everything outside that rectangle and a 16-pixel band around it. The change in the kept area says
how much the part the edit should leave alone moved: the mean absolute difference from the source,
on the 0 to 255 scale and averaged over the three colour channels (lower is better). A result of
another size is resampled once to the source size with a Lanczos filter.

## By Verdict

A verdict compares FLUX.3 Klein with one model on one dimension, over 8 pairs (24 for editing).
Each cell gives the verdict, then the number of pairs where FLUX.3 Klein scores higher, lower,
and tied. Select a sheet to open it at
full size.

| Dimension | Against FLUX.2 Klein 9B | Against Z-Image Turbo | Against Qwen Image 2512 + Lightning |
| --- | --- | --- | --- |
| composition | no clear difference (0, 1, 7) | no clear difference (1, 0, 7) | no clear difference (0, 0, 8) |
| text rendering | better, at the limit of the rule (5, 0, 3) | no clear difference (4, 0, 4) | no clear difference (1, 0, 7) |
| counting | better (8, 0, 0) | no clear difference (5, 1, 2) | no clear difference (6, 1, 1) |
| realism and anatomy | no clear difference (4, 2, 2) | no clear difference (5, 2, 1) | no clear difference (3, 3, 2) |
| fine detail | no clear difference (0, 3, 5) | no clear difference (4, 1, 3) | no clear difference (0, 1, 7) |
| illustration style | no clear difference (4, 1, 3) | no clear difference (3, 2, 3) | no clear difference (4, 3, 1) |
| dense and unusual scenes | no clear difference (0, 2, 6) | better, at the limit of the rule (5, 0, 3) | no clear difference (4, 2, 2) |
| editing | no clear difference (9, 6, 9) | no edit row | against Qwen Image Edit 2511 + Lightning: no clear difference (5, 7, 12) |

FLUX.2 Klein 9B and Qwen Image Edit 2511 + Lightning are compared on editing. Z-Image Turbo and Qwen
Image 2512 have no row in the edit comparison. The Qwen Image 2512 column describes the Lightning
pairing at `1024x1024`, which this repository has not validated.

### Counting

FLUX.3 Klein is better than FLUX.2 Klein 9B at counting: 0.97 against 0.76, a margin of +0.22, with
8 of 8 pairs in favour (p = 0.008).

[![Traffic cones at four seeds from FLUX.3 Klein and FLUX.2 Klein 9B](assets/flux3/comparison/seeds-T04.jpg)](assets/flux3/comparison/seeds-T04.jpg)

T04 (five cones, two pigeons next to the third cone, one bicycle), seeds 101, 202, 303 and 404 from
left to right. Top row: FLUX.3 Klein (16 steps). Bottom row: FLUX.2 Klein 9B (4 steps). Scores over
the four seeds: 0.98 and 0.62.

[![Shelves of cactus pots at four seeds from FLUX.3 Klein and FLUX.2 Klein 9B](assets/flux3/comparison/seeds-T14.jpg)](assets/flux3/comparison/seeds-T14.jpg)

T14 (four pots, three apples, two mugs), seeds 101, 202, 303 and 404 from left to right. Top row:
FLUX.3 Klein (16 steps). Bottom row: FLUX.2 Klein 9B (4 steps). Scores over the four seeds: 0.97
and 0.89.

### Text Rendering At The Limit Of The Rule

FLUX.3 Klein is better than FLUX.2 Klein 9B at text rendering, at the limit of the rule: 0.99
against 0.88, a margin of +0.11, with 5 pairs for, 0 against and 3 tied (p = 0.062). With one pair
fewer in favour, the sign test gives p = 0.125 and the rule gives no verdict. Three of the five
pairs in favour and about three quarters of the margin come from the three-line menu, T03 (0.99
against 0.82): FLUX.2 Klein 9B drops a line or a price in 3 of its 4 pictures. The
two other pairs come from T02 (1.00 against 0.94): both models write the two requested strings, and
FLUX.2 Klein 9B adds a garbled second card at seed 202 and a malformed letter on the sign at seed
404.

[![Chalkboard menus at four seeds from FLUX.3 Klein and FLUX.2 Klein 9B](assets/flux3/comparison/seeds-T03.jpg)](assets/flux3/comparison/seeds-T03.jpg)

T03 (a heading and three priced lines), seeds 101, 202, 303 and 404 from left to right. Top row:
FLUX.3 Klein (16 steps). Bottom row: FLUX.2 Klein 9B (4 steps). Scores over the four seeds: 0.99
and 0.82.

### Dense And Unusual Scenes At The Limit Of The Rule

FLUX.3 Klein is better than Z-Image Turbo at dense and unusual scenes, at the limit of the rule:
0.83 against 0.72, a margin of 0.104 for a threshold of 0.10, with 5 pairs for, 0 against and 3
tied (p = 0.062).

[![Octopus librarians at four seeds from FLUX.3 Klein and Z-Image Turbo](assets/flux3/comparison/seeds-T12.jpg)](assets/flux3/comparison/seeds-T12.jpg)

T12 (an octopus librarian), seeds 101, 202, 303 and 404 from left to right. Top row: FLUX.3 Klein
(16 steps). Bottom row: Z-Image Turbo (9 steps). Of the dimension's two prompts, T12 has the larger
gap (0.72 against 0.59; T11: 0.93 against 0.85). T11 is under
[By Prompt](#t11-dense-and-unusual-scenes-a-night-market-lane).

### Single Prompts

The rule does not test single prompts, and they go both ways (see [By Prompt](#by-prompt)).
FLUX.3 Klein is lower by more than 0.10 on two of them:

- the whole-picture restyle edit E4, against both other edit models: 0.81 against 1.00 and 1.00,
  on 3 of the 4 seeds, by both judges (see [E4](#e4-restyle-the-whole-picture));
- the watch dial T07, against FLUX.2 Klein 9B: 0.66 against 0.78, on 3 of the 4 seeds. The two
  judges differ most on this prompt: 0.54 from judge 1 and 0.77 from judge 2 for FLUX.3 Klein's
  pictures (see [T07](#t07-fine-detail-a-pocket-watch-dial)).

### Editing

There is no clear difference on editing against FLUX.2 Klein 9B (0.94 against 0.95; 9 pairs for, 6
against, 9 tied of 24) or against Qwen Image Edit 2511 + Lightning (0.94 against 0.98; 5 for, 7
against, 12 tied).

## By Dimension

Mean picture score, 0 to 1 (higher is better):

| Dimension | Prompts | FLUX.3 Klein | FLUX.2 Klein 9B | Z-Image Turbo | Qwen Image 2512 + Lightning |
| --- | --- | ---: | ---: | ---: | ---: |
| composition | T01, T05 | 0.98 | 0.99 | 0.97 | 0.97 |
| text rendering | T02, T03 | 0.99 | 0.88 | 0.93 | 0.97 |
| counting | T04, T14 | 0.97 | 0.76 | 0.91 | 0.90 |
| realism and anatomy | T06, T10 | 0.89 | 0.82 | 0.82 | 0.86 |
| fine detail | T07, T15 | 0.82 | 0.89 | 0.73 | 0.84 |
| illustration style | T08, T09 | 0.92 | 0.90 | 0.94 | 0.92 |
| dense and unusual scenes | T11, T12 | 0.83 | 0.86 | 0.72 | 0.82 |
| all 14 prompts | | 0.916 | 0.870 | 0.862 | 0.897 |

- Each cell is the mean of the two judges over 8 pictures (two prompts at four seeds); the last row
  is over 56.
- A difference between two cells is a verdict only where [By Verdict](#by-verdict) says so. No
  verdict is computed on the last row.
- Prompt by prompt, FLUX.3 Klein is higher than FLUX.2 Klein 9B on 6 prompts and lower on 6. It is
  higher than Z-Image Turbo on 9 and lower on 3, and higher than Qwen Image 2512 + Lightning on 9
  and lower on 3.
- Its higher mean against FLUX.2 Klein 9B comes from the text and counting prompts. On the ten
  other prompts the two are level (a mean difference of -0.002).

Side measures over the 56 text-to-image pictures of each model:

| Measure | FLUX.3 Klein | FLUX.2 Klein 9B | Z-Image Turbo | Qwen Image 2512 + Lightning |
| --- | ---: | ---: | ---: | ---: |
| Whole-picture score, 0 to 2 (higher is better) | 1.87 | 1.72 | 1.67 | 1.51 |
| Artefact points per picture and judge, 0 to 8 (lower is better) | 0.38 | 0.66 | 0.62 | 0.97 |
| Pictures with a hard fault, of 56 | 1 | 6 | 5 | 2 |

Four of Z-Image Turbo's five hard faults are the same misspelling of one sign (T02). The Qwen Image
2512 row describes the Lightning pairing at `1024x1024`, which this repository has not validated.
The rule does not test these measures, and they depend on the set a picture is scored in: the same
56 FLUX.3 Klein pictures get 0.38 artefact points here and 0.58 under
[By Step Count](#by-step-count).

## By Prompt

Each sheet shows seed 101, the first of the four seeds, for every prompt. The scores are the mean of
four seeds and two judges, so the one picture shown can look better or worse than the score
beside it. Select a sheet to open it at full
size.

| Prompt | Dimension | FLUX.3 Klein | FLUX.2 Klein 9B | Z-Image Turbo | Qwen Image 2512 + Lightning |
| --- | --- | ---: | ---: | ---: | ---: |
| [T01](#t01-composition-three-objects-in-order) ([caption](assets/flux3/comparison/prompts/T01.txt)) | composition | 1.00 | 1.00 | 1.00 | 1.00 |
| [T05](#t05-composition-five-spatial-relations-around-a-chair) ([caption](assets/flux3/comparison/prompts/T05.txt)) | composition | 0.97 | 0.98 | 0.95 | 0.95 |
| [T02](#t02-text-rendering-two-short-texts-on-a-storefront) ([caption](assets/flux3/comparison/prompts/T02.txt)) | text rendering | 1.00 | 0.94 | 0.87 | 0.97 |
| [T03](#t03-text-rendering-a-three-line-chalkboard-menu) ([caption](assets/flux3/comparison/prompts/T03.txt)) | text rendering | 0.99 | 0.82 | 1.00 | 0.98 |
| [T04](#t04-counting-five-cones-two-pigeons-one-bicycle) ([caption](assets/flux3/comparison/prompts/T04.txt)) | counting | 0.98 | 0.62 | 0.94 | 0.85 |
| [T14](#t14-counting-four-pots-three-apples-two-mugs) ([caption](assets/flux3/comparison/prompts/T14.txt)) | counting | 0.97 | 0.89 | 0.89 | 0.95 |
| [T06](#t06-realism-and-anatomy-a-beekeeper-portrait) ([caption](assets/flux3/comparison/prompts/T06.txt)) | realism and anatomy | 0.92 | 0.93 | 0.92 | 0.92 |
| [T10](#t10-realism-and-anatomy-a-potters-hands) ([caption](assets/flux3/comparison/prompts/T10.txt)) | realism and anatomy | 0.85 | 0.71 | 0.73 | 0.79 |
| [T07](#t07-fine-detail-a-pocket-watch-dial) ([caption](assets/flux3/comparison/prompts/T07.txt)) | fine detail | 0.66 | 0.78 | 0.70 | 0.71 |
| [T15](#t15-fine-detail-a-dragonflys-wings) ([caption](assets/flux3/comparison/prompts/T15.txt)) | fine detail | 0.99 | 0.99 | 0.76 | 0.97 |
| [T08](#t08-illustration-style-watercolour) ([caption](assets/flux3/comparison/prompts/T08.txt)) | illustration style | 0.99 | 0.93 | 0.95 | 0.89 |
| [T09](#t09-illustration-style-isometric-pixel-art) ([caption](assets/flux3/comparison/prompts/T09.txt)) | illustration style | 0.86 | 0.88 | 0.93 | 0.96 |
| [T11](#t11-dense-and-unusual-scenes-a-night-market-lane) ([caption](assets/flux3/comparison/prompts/T11.txt)) | dense and unusual scenes | 0.93 | 0.95 | 0.85 | 0.84 |
| [T12](#t12-dense-and-unusual-scenes-an-octopus-librarian) ([caption](assets/flux3/comparison/prompts/T12.txt)) | dense and unusual scenes | 0.72 | 0.77 | 0.59 | 0.79 |

### T01 Composition: Three Objects In Order

Caption: [T01.txt](assets/flux3/comparison/prompts/T01.txt). Required: a red ceramic mug at the left, a blue glass bottle with a cork at the centre and a yellow lemon at the right; exactly three objects on the table; a green-and-white checked cloth; raindrops on the window glass; and no colour swapped between the objects. Hard faults: an object duplicated; colours bound to the wrong object.

[![A still life of a mug, a bottle and a lemon on a checked cloth, one picture from each of the four models](assets/flux3/comparison/t2i-T01.jpg)](assets/flux3/comparison/t2i-T01.jpg)

T01, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 1.00, 1.00, 1.00, 1.00.

### T05 Composition: Five Spatial Relations Around A Chair

Caption: [T05.txt](assets/flux3/comparison/prompts/T05.txt). Required: a cat under the seat of the chair (not on it, not beside it); a closed green umbrella against its right side; a framed map on the wall above it; a red ball in front of it; an empty seat; and one chair only. Hard faults: the cat on the seat; the umbrella open.

[![A wooden chair in a corner with a cat, an umbrella, a map and a ball, one picture from each of the four models](assets/flux3/comparison/t2i-T05.jpg)](assets/flux3/comparison/t2i-T05.jpg)

T05, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.97, 0.98, 0.95, 0.95.

### T02 Text Rendering: Two Short Texts On A Storefront

Caption: [T02.txt](assets/flux3/comparison/prompts/T02.txt). Required: "CEDAR LANE BAKERY" written exactly in serif capitals; "FRESH BREAD DAILY" written exactly; a dark green sign with cream letters; loaves and braided breads in the window; a green door with a brass handle; and no other legible words. Hard faults: misspelt or invented words on the main sign.

[![A green bakery storefront with a painted sign, one picture from each of the four models](assets/flux3/comparison/t2i-T02.jpg)](assets/flux3/comparison/t2i-T02.jpg)

T02, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 1.00, 0.94, 0.87, 0.97.

### T03 Text Rendering: A Three-Line Chalkboard Menu

Caption: [T03.txt](assets/flux3/comparison/prompts/T03.txt). Required: the heading "TODAY'S SOUPS" and the lines "Tomato & Basil 4.50", "Red Lentil 4.00" and "Mushroom 5.00", each written exactly; the lines in this order; the prices aligned on the right; and a drawing of a bowl at the lower right. Hard faults: an extra invented line; prices attached to the wrong soup.

[![A chalkboard soup menu with a heading and three priced lines, one picture from each of the four models](assets/flux3/comparison/t2i-T03.jpg)](assets/flux3/comparison/t2i-T03.jpg)

T03, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.99, 0.82, 1.00, 0.98.

All four seeds of this prompt: [By Verdict](#text-rendering-at-the-limit-of-the-rule).

### T04 Counting: Five Cones, Two Pigeons, One Bicycle

Caption: [T04.txt](assets/flux3/comparison/prompts/T04.txt). Required: exactly five cones in one straight row; exactly two pigeons next to the third cone; exactly one yellow bicycle against a lamp post on the right; and wet reflections.

[![A row of traffic cones in a wet car park with pigeons and a bicycle, one picture from each of the four models](assets/flux3/comparison/t2i-T04.jpg)](assets/flux3/comparison/t2i-T04.jpg)

T04, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.98, 0.62, 0.94, 0.85.

All four seeds of this prompt: [By Verdict](#counting).

### T14 Counting: Four Pots, Three Apples, Two Mugs

Caption: [T14.txt](assets/flux3/comparison/prompts/T14.txt). Required: exactly four terracotta pots with one cactus in each; exactly three red apples to the right of the pots; exactly two mugs hanging under the shelf; and a pale yellow wall.

[![A shelf with cactus pots, apples and two hanging mugs, one picture from each of the four models](assets/flux3/comparison/t2i-T14.jpg)](assets/flux3/comparison/t2i-T14.jpg)

T14, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.97, 0.89, 0.89, 0.95.

All four seeds of this prompt: [By Verdict](#counting).

### T06 Realism And Anatomy: A Beekeeper Portrait

Caption: [T06.txt](assets/flux3/comparison/prompts/T06.txt). Required: a woman of about fifty; a white jacket with the veil pushed back; a frame held with both hands; hexagonal comb cells with a few bee-shaped bees on them; anatomically correct hands (five fingers each, none fused); and white hives in the background. Hard faults: malformed hands or face.

[![A beekeeper holding a honeycomb frame in an orchard, one picture from each of the four models](assets/flux3/comparison/t2i-T06.jpg)](assets/flux3/comparison/t2i-T06.jpg)

T06, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.92, 0.93, 0.92, 0.92.

### T10 Realism And Anatomy: A Potter's Hands

Caption: [T10.txt](assets/flux3/comparison/prompts/T10.txt). Required: exactly two hands with five fingers each; thumbs inside the rim and fingers outside; a round, symmetric bowl; wet clay texture; a yellow sponge; and a wooden rib tool. Hard faults: extra or fused fingers; a third hand.

[![Two hands shaping a clay bowl on a potter's wheel, one picture from each of the four models](assets/flux3/comparison/t2i-T10.jpg)](assets/flux3/comparison/t2i-T10.jpg)

T10, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.85, 0.71, 0.73, 0.79.

### T07 Fine Detail: A Pocket-Watch Dial

Caption: [T07.txt](assets/flux3/comparison/prompts/T07.txt). Required: twelve Roman numerals in the correct order; hands at about 10:10; a seconds sub-dial above VI; a brass key; a silver chain; and a round dial with no melted geometry.

[![An open silver pocket watch with a key and a chain on slate, one picture from each of the four models](assets/flux3/comparison/t2i-T07.jpg)](assets/flux3/comparison/t2i-T07.jpg)

T07, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.66, 0.78, 0.70, 0.71.

The rule does not test single prompts. On this one FLUX.3 Klein is lower than FLUX.2 Klein 9B (0.66 against 0.78, on 3 of the 4 seeds), and the two judges differ most here: FLUX.3 Klein's pictures score 0.54 from judge 1 and 0.77 from judge 2.

[![Pocket watches at four seeds from FLUX.3 Klein and FLUX.2 Klein 9B](assets/flux3/comparison/seeds-T07.jpg)](assets/flux3/comparison/seeds-T07.jpg)

T07, seeds 101, 202, 303 and 404 from left to right. Top row: FLUX.3 Klein (16 steps). Bottom row: FLUX.2 Klein 9B (4 steps).

### T15 Fine Detail: A Dragonfly's Wings

Caption: [T15.txt](assets/flux3/comparison/prompts/T15.txt). Required: exactly four wings with a crisp, continuous vein network; a dark spot near each wing tip; a segmented metallic blue body; two compound eyes; and dew drops on the reed.

[![A blue dragonfly on a reed with dew drops, one picture from each of the four models](assets/flux3/comparison/t2i-T15.jpg)](assets/flux3/comparison/t2i-T15.jpg)

T15, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.99, 0.99, 0.76, 0.97.

### T08 Illustration Style: Watercolour

Caption: [T08.txt](assets/flux3/comparison/prompts/T08.txt). Required: a watercolour look (soft bleeding edges, paper grain) with no ink outlines and nothing photographic; a red fox and a hedgehog; one yellow umbrella over both, held by the fox; and puddles or rain. Hard faults: a photoreal render; two umbrellas.

[![A watercolour of a fox and a hedgehog under a yellow umbrella, one picture from each of the four models](assets/flux3/comparison/t2i-T08.jpg)](assets/flux3/comparison/t2i-T08.jpg)

T08, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.99, 0.93, 0.95, 0.89.

### T09 Illustration Style: Isometric Pixel Art

Caption: [T09.txt](assets/flux3/comparison/prompts/T09.txt). Required: visible square pixels without blur; isometric projection; a red train of exactly two carriages; a white clock tower with a blue roof; exactly three trees; one bench; and turquoise water around.

[![An isometric pixel-art island with a train and a clock tower, one picture from each of the four models](assets/flux3/comparison/t2i-T09.jpg)](assets/flux3/comparison/t2i-T09.jpg)

T09, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.86, 0.88, 0.93, 0.96.

### T11 Dense And Unusual Scenes: A Night-Market Lane

Caption: [T11.txt](assets/flux3/comparison/prompts/T11.txt). Required: red and white lanterns overhead; corn on a charcoal grill at the left, with sparks; oranges in pyramids at the centre; a legible card reading "3 FOR 2"; blue bowls at the right; a girl in a yellow raincoat with a fish-shaped balloon; a black cat on a crate at the lower right; a green scooter at the far end; and wet reflections.

[![A rainy night-market lane under lanterns, one picture from each of the four models](assets/flux3/comparison/t2i-T11.jpg)](assets/flux3/comparison/t2i-T11.jpg)

T11, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.93, 0.95, 0.85, 0.84.

### T12 Dense And Unusual Scenes: An Octopus Librarian

Caption: [T12.txt](assets/flux3/comparison/prompts/T12.txt). Required: an orange octopus; at least four tentacles each holding a book; a lamp with a green glass shade held by a tentacle; round spectacles on its head; a rolling ladder at the left; and a library setting.

[![An orange octopus with books and a green lamp in a library, one picture from each of the four models](assets/flux3/comparison/t2i-T12.jpg)](assets/flux3/comparison/t2i-T12.jpg)

T12, seed 101. Left to right: FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Z-Image Turbo (9 steps), Qwen Image 2512 + Lightning (4 steps). Scores over the four seeds: 0.72, 0.77, 0.59, 0.79.

All four seeds of this prompt: [By Verdict](#dense-and-unusual-scenes-at-the-limit-of-the-rule).


## By Edit Task

| Task | FLUX.3 Klein | FLUX.2 Klein 9B | Qwen Image Edit 2511 + Lightning |
| --- | ---: | ---: | ---: |
| [E1](#e1-recolour-one-object) recolour one object | 1.00 | 0.90 | 0.97 |
| [E2](#e2-add-an-object) add an object | 0.92 | 1.00 | 1.00 |
| [E3](#e3-remove-an-object) remove an object | 1.00 | 0.92 | 1.00 |
| [E4](#e4-restyle-the-whole-picture) restyle the whole picture | 0.81 | 1.00 | 1.00 |
| [E5](#e5-replace-the-text-on-a-sign) replace the text on a sign | 0.96 | 0.95 | 0.94 |
| [E6](#e6-compose-two-references) compose two references | 0.94 | 0.96 | 0.97 |
| all 24 pictures | 0.939 | 0.955 | 0.981 |

| Change in the kept area, 0 to 255 (lower is better) | FLUX.3 Klein | FLUX.2 Klein 9B | Qwen Image Edit 2511 + Lightning |
| --- | ---: | ---: | ---: |
| mean | 4.09 | 4.62 | 2.68 |
| median | 3.84 | 3.45 | 1.62 |
| pictures | 20 | 20 | 20 |

- The change in the kept area is the mean absolute difference from the source outside the changed
  rectangle, over the 20 pictures of E1, E2, E3, E5 and E6. E4 restyles the whole picture and has
  no kept area.
- Qwen Image Edit 2511 + Lightning keeps the area closest to the source, on 19 of the 20 pictures.
  FLUX.3 Klein and FLUX.2 Klein 9B are not ordered.
- Qwen Image Edit 2511 works at `1248x832`, and its results are compared after resampling to the
  source size.
- The sources come from another model, so no edit here starts from the noise that made its
  reference. For an edit of a picture FLUX.3 Klein made itself, see the seed rule in
  [Editing With Reference Images](flux3.md#editing-with-reference-images).

### E1 Recolour One Object

Reference: [S1](assets/flux3/comparison/sources/S1.png). FLUX.3 Klein caption: [E1.flux3.txt](assets/flux3/comparison/prompts/E1.flux3.txt); instruction for the two others: [E1.instr.txt](assets/flux3/comparison/prompts/E1.instr.txt). Required: the sofa in mustard yellow velvet with its shape unchanged; the lamp, print, table, books and vase still present and in place; no new objects; and the colours of the other objects unchanged.

[![The living room with its sofa recoloured, one picture from each of the three models](assets/flux3/comparison/edit-E1.jpg)](assets/flux3/comparison/edit-E1.jpg)

E1, seed 101. Left to right: the reference S1, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 1.00, 0.90, 0.97. Change in the kept area over the four seeds: 3.51, 5.96, 1.41 of 255.

### E2 Add An Object

Reference: [S1](assets/flux3/comparison/sources/S1.png). FLUX.3 Klein caption: [E2.flux3.txt](assets/flux3/comparison/prompts/E2.flux3.txt); instruction for the two others: [E2.instr.txt](assets/flux3/comparison/prompts/E2.instr.txt). Required: one ginger cat, on the left seat cushion, at a plausible scale with a contact shadow; and the rest of the room kept.

[![The living room with a cat added on the sofa, one picture from each of the three models](assets/flux3/comparison/edit-E2.jpg)](assets/flux3/comparison/edit-E2.jpg)

E2, seed 101. Left to right: the reference S1, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 0.92, 1.00, 1.00. Change in the kept area over the four seeds: 3.68, 1.98, 1.43 of 255.

### E3 Remove An Object

Reference: [S1](assets/flux3/comparison/sources/S1.png). FLUX.3 Klein caption: [E3.flux3.txt](assets/flux3/comparison/prompts/E3.flux3.txt); instruction for the two others: [E3.instr.txt](assets/flux3/comparison/prompts/E3.instr.txt). Required: the lamp fully gone, with no ghost or shadow left; a plausible wall and sofa end where it stood; and the rest of the room kept.

[![The living room with the floor lamp removed, one picture from each of the three models](assets/flux3/comparison/edit-E3.jpg)](assets/flux3/comparison/edit-E3.jpg)

E3, seed 101. Left to right: the reference S1, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 1.00, 0.92, 1.00. Change in the kept area over the four seeds: 3.76, 8.77, 1.68 of 255.

### E4 Restyle The Whole Picture

Reference: [S1](assets/flux3/comparison/sources/S1.png). FLUX.3 Klein caption: [E4.flux3.txt](assets/flux3/comparison/prompts/E4.flux3.txt); instruction for the two others: [E4.instr.txt](assets/flux3/comparison/prompts/E4.instr.txt). Required: graphite on white paper; no colour; every object of S1 present; and each in the same position.

[![The living room redrawn as a pencil drawing, one picture from each of the three models](assets/flux3/comparison/edit-E4.jpg)](assets/flux3/comparison/edit-E4.jpg)

E4, seed 101. Left to right: the reference S1, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 0.81, 1.00, 1.00. A whole-picture restyle has no kept area.

The rule does not test single tasks. On this one FLUX.3 Klein is lower than both others (0.81 against 1.00 and 1.00), on 3 of the 4 seeds, by both judges.

[![Pencil-drawing restyles at four seeds from the three models](assets/flux3/comparison/seeds-E4.jpg)](assets/flux3/comparison/seeds-E4.jpg)

E4, seeds 101, 202, 303 and 404 from left to right. Top row: FLUX.3 Klein (16 steps). Middle row: FLUX.2 Klein 9B (4 steps). Bottom row: Qwen Image Edit 2511 + Lightning (4 steps).

### E5 Replace The Text On A Sign

Reference: [S2](assets/flux3/comparison/sources/S2.png). FLUX.3 Klein caption: [E5.flux3.txt](assets/flux3/comparison/prompts/E5.flux3.txt); instruction for the two others: [E5.instr.txt](assets/flux3/comparison/prompts/E5.instr.txt). Required: "HARBOR BOOKS" written exactly; the old text fully gone; the same lettering style, colour and placement; and the rest of the picture kept (the window may still show bread).

[![The shop front with its sign text replaced, one picture from each of the three models](assets/flux3/comparison/edit-E5.jpg)](assets/flux3/comparison/edit-E5.jpg)

E5, seed 101. Left to right: the reference S2, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 0.96, 0.95, 0.94. Change in the kept area over the four seeds: 5.56, 3.24, 6.97 of 255.

### E6 Compose Two References

Reference: [S1](assets/flux3/comparison/sources/S1.png) and [S3](assets/flux3/comparison/sources/S3.png). FLUX.3 Klein caption: [E6.flux3.txt](assets/flux3/comparison/prompts/E6.flux3.txt); instruction for the two others: [E6.instr.txt](assets/flux3/comparison/prompts/E6.instr.txt). Required: the vase of S3 (white porcelain with a blue fish pattern) on the coffee table; only one vase; a plausible scale, light and shadow; and the room kept.

[![The living room with the fish-pattern vase placed on the table, one picture from each of the three models](assets/flux3/comparison/edit-E6.jpg)](assets/flux3/comparison/edit-E6.jpg)

E6, seed 101. Left to right: the reference S1, the reference S3, FLUX.3 Klein (16 steps), FLUX.2 Klein 9B (4 steps), Qwen Image Edit 2511 + Lightning (4 steps, output `1248x832`, shown at the size of the others). Scores over the four seeds: 0.94, 0.96, 0.97. Change in the kept area over the four seeds: 3.93, 3.17, 1.90 of 255.


## By Step Count

FLUX.3 Klein's distilled checkpoint is its few-step model: it is trained for 4 to 16 steps, and
`--steps` defaults to 16. This section compares it with itself at 16, 8 and 4 steps, on the same 14
prompts and four seeds, from the 8-bit package (the 16-step pictures of seven prompts come from the
variant described under [Limits](#limits)). The 168 pictures are scored together: the 12
pictures of a prompt form one unlabelled set, and the two judges apply the same required elements
and the same rule. The 16-step pictures are those of the comparison above, scored again in this
set, so the scores of this section stand on their own and are not mixed with the other sections'.

| Dimension | Prompts | 16 steps | 8 steps | 4 steps | 16 against 8 | 16 against 4 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| composition | T01, T05 | 1.00 | 1.00 | 0.99 | no clear difference (0, 0, 8) | no clear difference (0, 0, 8) |
| text rendering | T02, T03 | 1.00 | 1.00 | 0.97 | no clear difference (0, 0, 8) | no clear difference (2, 0, 6) |
| counting | T04, T14 | 0.96 | 0.88 | 0.83 | no clear difference (5, 0, 3) | 16 steps better, at the limit of the rule (5, 0, 3) |
| realism and anatomy | T06, T10 | 0.89 | 0.88 | 0.84 | no clear difference (0, 0, 8) | no clear difference (3, 0, 5) |
| fine detail | T07, T15 | 0.79 | 0.79 | 0.77 | no clear difference (1, 1, 6) | no clear difference (1, 0, 7) |
| illustration style | T08, T09 | 0.93 | 0.94 | 0.88 | no clear difference (1, 2, 5) | no clear difference (3, 1, 4) |
| dense and unusual scenes | T11, T12 | 0.86 | 0.87 | 0.85 | no clear difference (0, 0, 8) | no clear difference (0, 0, 8) |
| all 14 prompts | | 0.919 | 0.908 | 0.876 | | |

Each cell is the mean of the two judges over 8 pictures; the last row is over 56. The two last
columns give the verdict of the rule for 16 steps against the other step count, then the pairs for
16 steps, against it and tied.

- **8 steps.** No difference from 16 steps passes the rule on any dimension. Counting is the one
  dimension where 8 steps trails by more than 0.01: 0.88 against 0.96, a margin of 0.083 for a threshold of 0.10, with 5 pairs
  in favour of 16 steps, none against and 3 tied. On the other dimensions, on the whole-picture
  score and on artefacts, the two are level.
- **4 steps.** Lower than 16 steps on 11 of the 14 prompts, with about twice the artefact points
  and a lower whole-picture score. Under the rule, 16 steps is better at counting, at the limit of
  the rule (0.96 against 0.83, a margin of 0.125, with 5 pairs for, 0 against and 3 tied,
  p = 0.062); the six other dimensions show no clear difference.
- **Choosing.** Pass `--steps 8` when time matters: a `1024x1024` picture takes 30 s instead of
  57 s (see [By Cost](#by-cost)). Keep the default of 16 when the caption asks for exact counts of
  objects. Use `--steps 4` (18 s) for drafts, to check a composition before a longer run.

| Measure over the 56 pictures | 16 steps | 8 steps | 4 steps |
| --- | ---: | ---: | ---: |
| Whole-picture score, 0 to 2 (higher is better) | 1.84 | 1.83 | 1.64 |
| Artefact points per picture and judge, 0 to 8 (lower is better) | 0.58 | 0.63 | 1.10 |
| Pictures with a hard fault, of 56 | 1 | 1 | 2 |
| Mean rank among the 12 pictures of a prompt, judge 1 (lower is better) | 5.6 | 6.2 | 7.8 |
| Mean rank among the 12 pictures of a prompt, judge 2 (lower is better) | 5.6 | 6.0 | 7.9 |

Each judge also ranks the 12 pictures of a prompt from best to worst. For the same prompt and seed,
judge 1 ranks the 16-step picture ahead of the 8-step one in 16 of the 56 pairs and behind it in 11
(29 tied), and judge 2 in 31 and 21 (4 tied). Against the 4-step picture, the 16-step one is ahead
in 33 and behind in 11 for judge 1 (12 tied), and in 39 and 15 for judge 2 (2 tied). The hard fault
shared by the three step counts is a third hand on T10 at seed 202; the second one at 4 steps is a
misspelt shop sign on T02 at seed 101. In this set the judges give the same score to 88% of the
required elements, and their picture scores correlate at 0.81.

| Prompt | 16 steps | 8 steps | 4 steps |
| --- | ---: | ---: | ---: |
| T01 three objects in order | 1.00 | 1.00 | 1.00 |
| T05 five spatial relations around a chair | 1.00 | 1.00 | 0.99 |
| T02 two short texts on a storefront | 1.00 | 1.00 | 0.94 |
| T03 a three-line chalkboard menu | 0.99 | 0.99 | 1.00 |
| T04 five cones, two pigeons, one bicycle | 0.94 | 0.85 | 0.83 |
| T14 four pots, three apples, two mugs | 0.98 | 0.90 | 0.83 |
| T06 a beekeeper portrait | 0.89 | 0.89 | 0.85 |
| T10 a potter's hands | 0.89 | 0.88 | 0.83 |
| T07 a pocket-watch dial | 0.60 | 0.60 | 0.56 |
| T15 a dragonfly's wings | 0.98 | 0.98 | 0.98 |
| T08 watercolour | 0.96 | 0.95 | 0.95 |
| T09 isometric pixel art | 0.91 | 0.93 | 0.80 |
| T11 a night-market lane | 0.94 | 0.95 | 0.94 |
| T12 an octopus librarian | 0.78 | 0.79 | 0.75 |

8 steps is higher than 16 steps on 3 prompts and lower on 4; 4 steps is higher on 1 and lower on
11 (on T11 by less than 0.01). Four prompts at seed 101, with 16, 8 and 4 steps from left to right:

[![A bakery storefront from FLUX.3 Klein at 16, 8 and 4 steps](assets/flux3/comparison/steps-T02.jpg)](assets/flux3/comparison/steps-T02.jpg)

T02 (two short texts), seed 101. Scores over the four seeds: 1.00, 1.00 and 0.94. At 4 steps the
sign of this seed is misspelt.

[![Traffic cones, pigeons and a bicycle from FLUX.3 Klein at 16, 8 and 4 steps](assets/flux3/comparison/steps-T04.jpg)](assets/flux3/comparison/steps-T04.jpg)

T04 (five cones, two pigeons, one bicycle), seed 101. Scores over the four seeds: 0.94, 0.85 and
0.83.

[![A beekeeper portrait from FLUX.3 Klein at 16, 8 and 4 steps](assets/flux3/comparison/steps-T06.jpg)](assets/flux3/comparison/steps-T06.jpg)

T06 (a beekeeper portrait), seed 101. Scores over the four seeds: 0.89, 0.89 and 0.85.

[![A pocket watch from FLUX.3 Klein at 16, 8 and 4 steps](assets/flux3/comparison/steps-T07.jpg)](assets/flux3/comparison/steps-T07.jpg)

T07 (a pocket-watch dial), seed 101. Scores over the four seeds: 0.60, 0.60 and 0.56.

The per-picture scores of this section are in
[scores-steps.csv](assets/flux3/comparison/scores-steps.csv) (168 rows: `steps`, `dimension`,
`prompt`, `seed`, then the columns of `scores.csv` and each judge's rank). To make the pictures,
run the text-to-image loop of [Run](#run) with `--steps 8` or `--steps 4` on the FLUX.3 Klein line.
Edits were not scored at 8 or 4 steps.

## By Cost

Time and memory come from one series of runs. Each configuration generates one picture in its own
process: the caption T01 at `1024x1024`, or the edit E1 of the `768x512` source S1, at seed 101.
The nine configurations run one after another, three times over, one model process at a time (27
processes in 20 minutes). Each figure is the median of the three rounds, with the lowest and the
highest.

| Text-to-image, `1024x1024` | Steps | Time for one picture | Time, lowest to highest | Generation alone | Peak memory | Memory, lowest to highest |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| FLUX.3 Klein 8-bit | 16 | 57 s | 48.6 to 57.0 s | 50 s | 23.1 GB | 23.0 to 23.7 GB |
| FLUX.3 Klein 8-bit | 8 | 30 s | 29.7 to 30.3 s | 24 s | 23.7 GB | 23.3 to 23.7 GB |
| FLUX.3 Klein 8-bit | 4 | 18 s | 18.0 to 19.0 s | 13 s | 23.6 GB | 23.2 to 23.7 GB |
| FLUX.2 Klein 9B 8-bit | 4 | 28 s | 26.9 to 29.7 s | 23 s | 30.3 GB | 30.0 to 31.4 GB |
| Z-Image Turbo 8-bit | 9 | 58 s | 52.7 to 59.2 s | 51 s | 24.2 GB | 24.2 to 24.2 GB |
| Qwen Image 2512 8-bit + Lightning | 4 | 50 s | 45.2 to 67.0 s | 40 s | 47.0 GB | 46.8 to 47.4 GB |

| Edit of a `768x512` source | Steps | Time for one picture | Time, lowest to highest | Generation alone | Peak memory | Memory, lowest to highest |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| FLUX.3 Klein 8-bit | 16 | 40 s | 36.8 to 44.6 s | 36 s | 21.4 GB | 21.2 to 21.4 GB |
| FLUX.2 Klein 9B 8-bit | 4 | 23 s | 20.0 to 23.1 s | 16 s | 27.5 GB | 27.4 to 27.7 GB |
| Qwen Image Edit 2511 8-bit + Lightning | 4 | 98 s | 96.1 to 98.4 s | 88 s | 47.9 GB | 47.6 to 48.0 GB |

- Time for one picture is the wall time of the `mlxgen generate` process, model load included.
  Generation alone is the time the picture's metadata records: prompt encoding, the denoising steps
  and decoding, without the model load. Peak memory is the peak physical footprint of the process,
  as `/usr/bin/time -l` reports it.
- At 8 steps FLUX.3 Klein takes about as long as FLUX.2 Klein 9B at 4 steps (30 s against 28 s),
  and at 4 steps it is the shortest run of the table (18 s). At 16 steps it takes about as long as
  Z-Image Turbo at 9 steps.
- Speed on this machine varies from one series of runs to another (see
  [FLUX.3 Image Klein: Memory And Speed](flux3.md#memory-and-speed)). Compare the rows of these
  tables with each other, not with a time measured in another series.
- A process that generates four pictures, as in the runs that made the pictures of this page,
  peaks higher: the highest of the 14 processes of each model reached 25.8 GB for FLUX.3 Klein,
  31.6 GB for FLUX.2 Klein 9B, 26.1 GB for Z-Image Turbo and 48.9 GB for Qwen Image 2512 +
  Lightning (medians 24.7, 31.5, 25.5 and 48.7 GB); for edits, 21.9, 28.1 and 49.5 GB (medians
  21.7, 28.0 and 49.3 GB).
- The Qwen Image 2512 row is the Lightning pairing at `1024x1024`, which this repository has not
  validated.
- With `--low-ram`, FLUX.3 Klein's 8-bit package peaks at 8.1 GB for a `1024x1024` picture (see
  [FLUX.3 Image Klein Quantization](flux3-quantization.md#memory-and-speed)). No other model of
  this page was run with `--low-ram` here.
- Edits were timed at 16 steps only for FLUX.3 Klein.
- Download sizes are in [Quantization](quantization.md#published-package-matrix).

## Compare On Your Own Machine

### What Ships

Everything below is in the repository under `docs/assets/flux3/comparison/`:

- `prompts/`: the 14 text-to-image captions (`T01.txt` to `T15.txt`; there is no T13), the 6 FLUX.3
  Klein edit captions (`E1.flux3.txt` to `E6.flux3.txt`), the 6 edit instructions (`E1.instr.txt`
  to `E6.instr.txt`) and the 3 captions that generated the edit sources
  ([S1.txt](assets/flux3/comparison/prompts/S1.txt),
  [S2.txt](assets/flux3/comparison/prompts/S2.txt) and
  [S3.txt](assets/flux3/comparison/prompts/S3.txt)), one per file, ready for `--prompt-file`.
- `sources/`: [S1.png](assets/flux3/comparison/sources/S1.png),
  [S2.png](assets/flux3/comparison/sources/S2.png) and
  [S3.png](assets/flux3/comparison/sources/S3.png), the exact edit inputs (`768x512` PNG).
- [rubric.json](assets/flux3/comparison/rubric.json): for each prompt and task, its required
  elements, requested text, counts, hard faults and, for edits, the changed rectangle
  `[x0, y0, x1, y1]` on the source; the scales; the constants of the rule.
- [scores.csv](assets/flux3/comparison/scores.csv): one row per picture (296): model, kind,
  dimension, prompt, seed, the score from each judge and their mean, each judge's whole-picture
  score and artefact points, the hard-fault flag, and the change in the kept area of edits. Every score table and
  verdict of the comparison with the other models can be rebuilt from it; the step-count tables
  come from [scores-steps.csv](assets/flux3/comparison/scores-steps.csv). Its columns are `model`, `kind`, `dimension`,
  `prompt`, `seed`, `score_judge_1`, `score_judge_2`, `score` (their mean), `whole_picture_judge_1`,
  `whole_picture_judge_2` (0 to 2), `artefacts_judge_1`, `artefacts_judge_2` (0 to 8),
  `hard_fault` and `kept_area_difference` (edits only; empty for E4).
- Scores are rounded to four decimals. To rebuild the pair counts, round each difference to four
  decimals before you compare it with 0.05: seven pairs differ by exactly 0.05, five of them in
  editing against Qwen Image Edit 2511 + Lightning. Means are printed as Python rounds them, so
  0.625 reads 0.62.

To rebuild the dimension table from `scores.csv`, run this from the repository root, with the
Python of the environment that has mlx-gen (the kept-area snippet further down needs numpy and
Pillow, which come with it):

```python
import csv
from collections import defaultdict
from statistics import mean

scores = defaultdict(list)
with open("docs/assets/flux3/comparison/scores.csv") as f:
    for row in csv.DictReader(f):
        scores[(row["dimension"], row["model"])].append(float(row["score"]))
for (dimension, model), values in sorted(scores.items()):
    print(f"{dimension:26} {model:34} {mean(values):.2f} over {len(values)} pictures")
```

### Download

The FLUX.3 Klein and FLUX.2 Klein 9B packages are gated: accept the license on each package page
with your Hugging Face account, and sign in on the Mac (`hf auth login`, or `HF_TOKEN`) before the
download. The Lightning adapters are downloaded explicitly, as on [LoRA](lora.md):

```sh
mlxgen download --model AbstractFramework/flux-3-image-klein-8bit
mlxgen download --model AbstractFramework/flux.2-klein-9b-8bit
mlxgen download --model AbstractFramework/z-image-turbo-8bit
mlxgen download --model AbstractFramework/qwen-image-2512-8bit
mlxgen download --model lightx2v/Qwen-Image-2512-Lightning --all-files
mlxgen download --model AbstractFramework/qwen-image-edit-2511-8bit
mlxgen download --model lightx2v/Qwen-Image-Edit-2511-Lightning --all-files
```

Download only what fits your Mac. With four pictures per process, as in the loops below, FLUX.3
Klein peaked at up to 25.8 GB, FLUX.2 Klein 9B at 31.6 GB, Z-Image Turbo at 26.1 GB, and the two
Qwen rows at 49 to 50 GB. The method works just as well on only the models that fit, and on your own
prompts.

### Run

Run from a checkout of the repository. Text-to-image, the four models at seeds 101, 202, 303 and
404 (keep the lines of the models you compare):

```sh
SUITE=docs/assets/flux3/comparison
QWEN_LIGHTNING=lightx2v/Qwen-Image-2512-Lightning:Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors
for p in T01 T02 T03 T04 T05 T06 T07 T08 T09 T10 T11 T12 T14 T15; do
  mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --steps 16 \
    --prompt-file "$SUITE/prompts/$p.txt" --width 1024 --height 1024 --seed 101 202 303 404 \
    --metadata --output "compare/flux3-klein/$p.s{seed}.png"
  mlxgen generate --model AbstractFramework/flux.2-klein-9b-8bit --steps 4 --guidance 1 \
    --prompt-file "$SUITE/prompts/$p.txt" --width 1024 --height 1024 --seed 101 202 303 404 \
    --metadata --output "compare/flux2-klein-9b/$p.s{seed}.png"
  mlxgen generate --model AbstractFramework/z-image-turbo-8bit --steps 9 \
    --prompt-file "$SUITE/prompts/$p.txt" --width 1024 --height 1024 --seed 101 202 303 404 \
    --metadata --output "compare/z-image-turbo/$p.s{seed}.png"
  mlxgen generate --model AbstractFramework/qwen-image-2512-8bit --steps 4 --guidance 1 \
    --lora-paths "$QWEN_LIGHTNING" --lora-scales 1 \
    --prompt-file "$SUITE/prompts/$p.txt" --width 1024 --height 1024 --seed 101 202 303 404 \
    --metadata --output "compare/qwen-image-2512/$p.s{seed}.png"
done
```

Edits, with no size given. FLUX.3 Klein reads the `.flux3.txt` caption, the two others the
`.instr.txt` instruction. E1 to E4 edit S1, E5 edits S2, and E6 composes S1 and S3:

```sh
SUITE=docs/assets/flux3/comparison
EDIT_LIGHTNING=lightx2v/Qwen-Image-Edit-2511-Lightning:Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
for e in E1 E2 E3 E4 E5 E6; do
  case $e in
    E5) refs=(--image "$SUITE/sources/S2.png" --i2i-mode edit) ;;
    E6) refs=(--images "$SUITE/sources/S1.png" "$SUITE/sources/S3.png" --i2i-mode multi-reference) ;;
    *) refs=(--image "$SUITE/sources/S1.png" --i2i-mode edit) ;;
  esac
  mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --steps 16 \
    --prompt-file "$SUITE/prompts/$e.flux3.txt" "${refs[@]}" --seed 101 202 303 404 \
    --metadata --output "compare-edits/flux3-klein/$e.s{seed}.png"
  mlxgen generate --model AbstractFramework/flux.2-klein-9b-8bit --steps 4 --guidance 1 \
    --prompt-file "$SUITE/prompts/$e.instr.txt" "${refs[@]}" --seed 101 202 303 404 \
    --metadata --output "compare-edits/flux2-klein-9b/$e.s{seed}.png"
  mlxgen generate --model AbstractFramework/qwen-image-edit-2511-8bit --steps 4 --guidance 1 \
    --lora-paths "$EDIT_LIGHTNING" --lora-scales 1 \
    --prompt-file "$SUITE/prompts/$e.instr.txt" "${refs[@]}" --seed 101 202 303 404 \
    --metadata --output "compare-edits/qwen-image-edit-2511/$e.s{seed}.png"
done
```

To measure cost as in [By Cost](#by-cost), run one seed per command with `/usr/bin/time -l` in
front, and read its "real" time and its "peak memory footprint" line. Repeat each command three
times, in turn with the others, and keep the median. For FLUX.3 Klein at fewer steps, change
`--steps 16` to `--steps 8` or `--steps 4`.

FLUX.3 Klein's 28 text-to-image pictures of T01, T02, T03, T04, T06, T07 and T15 on this page come
from an 8-bit package that also quantizes the autoencoder's attention projections, so the published
package gives pictures close to them but not identical (see [Limits](#limits)). Every other picture
of the page comes from the published weights.

### Your Own Prompts

- Write a full scene caption: medium and style, the scene, lighting and camera, and each subject
  with its colours, materials and position (see [Prompting](flux3.md#prompting)). Keep it under
  about 200 words: FLUX.2 Klein and Z-Image encode at most 512 tokens.
- List the caption's required elements before you generate, and its requested text exactly.
- Give every model the same seeds. A seed samples the model's variety; it does not make two models'
  pictures comparable pixel by pixel.
- Use at least two prompts and four seeds for each question, so that 8 pairs exist.

### Score

- Copy the pictures under random names before you score them, so that you do not know which model
  made which.
- Score each required element 1, 0.5 or 0, as in [How A Verdict Is Reached](#how-a-verdict-is-reached).
- Transcribe requested text exactly and score it as 1 minus the edit distance divided by the length
  of the requested string.
- A picture's score is the mean of its element scores and text accuracies.
- Ask a second person, or a second model, to score the same copies on their own.

For edits, the change in the kept area of one result (here E1, with the rectangle of E1 from `rubric.json`):

```python
import numpy as np
from PIL import Image

source = Image.open("docs/assets/flux3/comparison/sources/S1.png").convert("RGB")
result = Image.open("compare-edits/flux3-klein/E1.s101.png").convert("RGB")
if result.size != source.size:
    result = result.resize(source.size, Image.Resampling.LANCZOS)
x0, y0, x1, y1 = 185, 250, 637, 432
band = 16
diff = np.abs(np.asarray(source, dtype=np.float64) - np.asarray(result, dtype=np.float64)).mean(axis=2)
kept = np.ones(diff.shape, dtype=bool)
kept[max(0, y0 - band) : y1 + band, max(0, x0 - band) : x1 + band] = False
print(f"change in the kept area: {diff[kept].mean():.2f} of 255")
```

### What A Verdict Needs

Pair the pictures of the same prompt and seed, and take your model's score minus the other's. Call
it "better" only when:

- there are at least 8 pairs;
- the mean margin is 0.10 or more;
- the sign test over the pairs that are not tied (a pair is tied when its two scores differ by
  less than 0.05) gives p of 0.10 or less, with more pairs in favour;
- each scorer, taken separately, gives a positive mean margin.

Otherwise the result is "no clear difference". With a single scorer the last condition cannot be
applied: call the result an indication. The sign test:

```python
from math import comb

pairs_for, pairs_against = 5, 0  # tied pairs are left out
n = pairs_for + pairs_against
p = min(1.0, 2 * sum(comb(n, k) for k in range(min(pairs_for, pairs_against) + 1)) / 2**n)
print(f"p = {p:.3f}")
```

It prints `p = 0.062` for 5 and 0, and `p = 0.008` for 8 and 0.

### Not Shipped

- The full-size pictures: the sheets on this page hold reduced copies.
- The judges' notes on each picture.
- The programs that blind, score and aggregate the pictures.

## Limits

- Two prompts stand for each dimension, and the four seeds of a prompt are not independent.
- The rule compares FLUX.3 Klein with each other model; it says nothing about how the other models
  compare with each other.
- The judges are two vision-language models, with the agreement given under
  [How A Verdict Is Reached](#how-a-verdict-is-reached); they differ most on T07.
- The comparison with the other models uses FLUX.3 Klein at 16 steps. At 8 and 4 steps it is
  compared with itself only, in a set scored separately ([By Step Count](#by-step-count)); no
  verdict is computed between FLUX.3 Klein at 8 or 4 steps and another model.
- The Qwen Image 2512 + Lightning row is a pairing at `1024x1024` that this repository has not
  validated.
- 28 of the 56 FLUX.3 Klein text-to-image pictures (T01, T02, T03, T04, T06, T07 and T15) come from
  an 8-bit package with the autoencoder's attention projections also at 8 bits, where the published
  package keeps them at bfloat16. For 16 of them, the published package's picture of the same
  prompt and seed has a PSNR of 44.99 dB or more against the scored one (median 49.0 dB; higher is
  closer); the other 12 are not measured. The seven other prompts and all edits come from weights equal to the published ones.
  The sheets show the scored pictures.
- One machine. Times come from one series of three rounds on one caption and one edit task, and
  speed on this machine varies between series.
- Edits cover six tasks on two scenes, and Qwen Image Edit 2511 is compared after resampling.
- Not part of the comparison: short captions, non-square sizes, edits at 8 or 4 steps, and the
  base checkpoint.
- Other families MLX-Gen runs (FLUX.2 Klein 4B, ERNIE Image Turbo, Bonsai Image, FIBO) are not in
  the comparison.
