# Judging a grounded answer

A grounded question-answering system should be judged on more than whether the
answer sounds right. The first test is faithfulness: every statement in the
answer must be supported by a retrieved source, with nothing added from outside
the documents. An answer that cannot be traced to a source is a failure even if
it happens to be correct.

The second test is knowing when to abstain. A good system returns "not found"
when the documents do not cover the question, instead of guessing. Measuring this
needs questions whose answers are deliberately absent from the collection, so you
can check that the system stays silent rather than inventing an answer.

Citations are what make faithfulness checkable. When each sentence carries the
file and line range it came from, a reader can open the source and confirm it in
seconds, and a reviewer can audit the whole answer without trusting the system.
