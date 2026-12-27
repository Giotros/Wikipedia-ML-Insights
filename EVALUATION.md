# Evaluating a re-run

The interesting question for this experiment is not one snapshot. It is what
changes when the same pipeline runs on a newer Wikipedia dump.

## Keep fixed

- The pipeline code and its settings, unless the change itself is the thing
  being tested.
- The cleaning rules and feature definitions, so differences come from the
  data, not from quietly moving the goalposts.
- The report structure, so the two runs can be read side by side.

## Compare

- Dataset size and coverage before and after cleaning. A model can look
  better simply because hard rows disappeared.
- Headline metrics, with the same train and test split method.
- The top findings in the report. Which ones survive, which ones flip, and
  which ones were probably noise in a single snapshot.

## Watch out for

- Leakage between training and test data, especially when records repeat
  across dumps.
- Class balance shifting between dumps. Report it next to every metric.
- Reading a small metric move as a discovery. With one experiment and two
  commits, honest language beats confident language.

## Write it down

Add the new run to the report with its dump date and settings. Future me
should be able to tell what changed without archaeology.
