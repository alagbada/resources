# Yoruba numbers: review guide

The translators often get large Yoruba numbers wrong (in testing, 120 became "83" and
Psalm 23 became "the 32nd"). The plan is for the pipeline to insert numbers itself, from
a table a fluent Yoruba speaker has checked. `yoruba_numbers_review.csv` is that table.

**Status (2026-12-17): reviewed: all 394 drafted rows confirmed correct** (marked `y`).
The four year rows are still not drafted, so years are spelled out in English for the
translator and flagged in the report. `interpret.py` now uses this table (see
"How the pipeline uses it" below). Re-running `yoruba_numbers.py` keeps the answers.

Open it in Excel or Google Sheets. For each row, put **y** or **n** in `correct? (y/n)`,
write the right form in `correction` when it's wrong, and add anything useful in `notes`.

## What's in it (398 rows)

| Rows | What | Used for |
|---|---|---|
| 1–200 | Quantities: *ọkùnrin márùn-ún* (5 men) | "5 loaves", "120 years", "12 disciples" |
| 1–176 | Ordinals: *orí kẹta* (chapter 3) | Bible chapters (to 150) and verses (to 176) |
| 300–900 | Round hundreds | "500 years" |
| 2,000–10,000 | Round thousands | "5,000 men" |
| 1,000,000 | A million | |
| Years | Not drafted: please write your preferred form | "in 1947" |

## Review in this order (most of the value comes first)

1. **The 51 "basic word" rows** (1–15, 25, and the tens). Everything else is built from these.
2. **The 24 "base word (check)" rows**: the words for 110, 120 … 190 and the hundreds.
   I'm least sure of these.
3. **Spot-check the rule-built rows** (the `how_it_was_made` column says e.g. "1 + 20" or
   "30 − 4"). They all follow the same patterns. If a dozen spread across the range are
   right, the rest almost certainly are. If one is wrong, the pattern may be wrong:
   note which, and we'll fix the rule rather than every row.

## Style questions (please answer in `notes` or separately)

1. **Traditional or simplified counting?** For 120, the traditional word is *ọgọ́fà*; one
   translator instead produced *ọgọ́rùn-ún ogún* ("hundred twenty"). Which will your
   congregation understand best, especially younger members?
2. **Thousands:** modern *ẹgbẹ̀rún méjì* (2,000) or traditional words such as *ẹgbàá*?
3. **Years:** how should "in 1947" or "in 2026" be said in a sermon?
4. **Chapter and verse:** is *orí kẹta, ẹsẹ kẹrìndínlógún* (chapter 3, verse 16) how your
   church announces references? Is *ẹsẹ* written *ẹsẹ* or *ẹsẹ̀* in your Bible?

## After review

Send the filled sheet back. The pipeline will then insert reviewed numbers directly
(placeholders during translation, Yoruba words afterwards), and will leave any number
not in the table flagged for a human to check.

To regenerate the draft: `python translation/yoruba_numbers.py`.

## How the pipeline uses it

`sermon_analysis/number_slots.py`, called by `interpret.py`:

1. Before translation, each number with a reviewed form becomes a placeholder:
   "Jesus fed 5,000 men" → "Jesus fed #1# men" (AfriqueGemma) or "… NUMA men"
   (AfriNLLB/NLLB): each translator keeps a different style best. Scripture becomes one
   placeholder: "John 3:16" → "John #1#" = *orí kẹta, ẹsẹ kẹrìndínlógún*; ranges use *sí*
   ("8:28-30" → *orí kẹjọ, ẹsẹ kejìdínlọ́gbọ̀n sí ọgbọ̀n*). *sí* confirmed correct (2026-12-17).
2. After translation, each placeholder is replaced by the reviewed Yoruba words.
3. If the translator drops or repeats a placeholder, it tries again with the other style,
   then falls back to spelling the numbers out in English, and the report says to check them.
4. Numbers not in the table (years, 250, 1947, money, times, percentages, decimals) are
   spelled out in English and listed in the report.

5. **Word order: the count comes after the noun** ("búrẹ́dì márùn-ún", not "márùn-ún
   búrẹ́dì"). Two layers: AfriqueGemma is shown two examples of this order (in
   `examples.tsv`, used only for sentences with a placeholder); then, for every translator,
   a count placed before a noun listed in `counted_nouns.tsv` is moved after it.
   `counted_nouns.tsv` is a draft: please check it and add the nouns your sermons count.

Tested on 15 number-heavy sermon sentences: AfriNLLB and AfriqueGemma-12B kept every
placeholder (15/15), and 29 of 30 translations put the count after the noun; the one miss
(*apẹ̀rẹ̀*, basket) was a noun missing from the list and is now added.

Book names: AfriqueGemma's Yoruba book names (Jòhánù, Róòmù, Sáàmù) were confirmed correct;
AfriNLLB sometimes leaves them in English ("John", "Romans").
