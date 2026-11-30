# input_report

Answers a question about a folder of files with a report in a stated format: a JSON list
of findings, each naming the file it is in and quoting text copied from that file. Every
quote is checked against its file. A finding the file does not hold sends the report back
to the model, and a cited file that is not text stops the run with an error: nothing in
the report is taken on the model's word.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory ceo input_report/report --knob target=<folder> --knob question=<what to look for>`

- `target`: the folder to read. It is only read: the run works in its own copy.
- `question`: what to report, e.g. "every TODO left in the files".

## Outputs

Each run writes to its run folder, `.factory/interactive/input_report-report/` in the
project unless `--workdir` names another: the report at `result/files/report.json`, as
`[{"finding", "file", "quote"}]`, `result.json` and `verdict.json` (how many findings were
checked). `result/changes.patch` adds the report to the folder, if you want it there.

## Limits

It checks that each finding is in the files, not that the report found everything the
question asks about. It reads text files only.
