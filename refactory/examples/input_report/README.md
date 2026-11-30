# input_report

Reports every line of a folder that matches a pattern, with what each one is, in a stated
format: a JSON list of findings, each naming its file and quoting a whole line of it. A
scan for the pattern, not the model, decides which lines the report covers: a report that
leaves one out, or quotes a line that is not in its file (or is shorter than 12
characters), goes back to the model. A folder where nothing matches ends the run with an
empty report and the honest result, "not reproducible", before any model call; a file
that is not text stops the run with an error, since the scan could not read it.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory ceo input_report/report --knob target=<folder> --knob pattern=<regex> --knob question=<what to say>`

- `target`: the folder to read. It is only read: the run works in its own copy.
- `pattern`: a regular expression for the lines to report, e.g. `TODO`.
- `question`: what to say about each line, e.g. "what is left to do".

## Outputs

Each run writes to its run folder, `.factory/interactive/input_report-report/` in the
project unless `--workdir` names another: the report at `result/files/report.json`, as
`[{"finding", "file", "quote"}]`, `matches.json` (the lines the scan found),
`result.json`, `result/claim-before.json` (how many lines matched) and `verdict.json`.
`result/changes.patch` adds the report to the folder, if you want it there. Its score is 1
for a checked report, 0 when nothing matched.

## Limits

Which lines are reported, and every quote, are checked against the files; each finding's
text is the model's own words about its line, and is not checked. It reads text files
only, and finds only what the pattern matches.
