# Asking the controlled documents

Some documents about the carrier are controlled (CUI), under export control or proprietary. **No
cloud model may read them**, and you are one. That covers pages, tables of contents, pictures,
searches and error messages that show text. The owner lets a cloud model read *answers*, so a model
on the Agents computer reads the documents for you.

Everything lies in `/home/agents/private/pact/`, outside of every repository:

| Path | Holds | May you read it? |
| --- | --- | --- |
| `answers/answers.md` | Every answer so far | Yes |
| `answers/record.jsonl` | The answers with the exact words that prove them | No, only the owner |
| `originals/`, `text/`, `names.json`, `work/` | The documents, and what was made from them | No |

## How to get an answer

1. **Look first.** Search `answers/answers.md` for your question, and for the name of its decision or
   hardware entry. Often the answer is there.
2. **Ask only what the task needs,** and one thing at a time. Do not ask for summaries, lists of
   contents or "everything about" something.
3. Ask in at least two wordings:

   ```
   uv run tools/ask_documents.py --for TRK-004 \
     "Where does the payload get the time from, and how exact is it?" \
     "Which clock or time signal does the carrier give to an experiment, and with which error?"
   ```

   `--for` names the decision or hardware entry that needs the answer. The command starts the model,
   asks, checks, prints the answer, adds it to both files and stops the model. That takes about
   two minutes. If it reports too little memory or another thread, try again later.
4. **Judge the answer.** The script has already dropped every statement whose exact words do not
   stand on the page named, or do not hold its numbers. It cannot tell whether the words mean what
   the model says, or whether they are about our own place on the carrier. So distrust an answer
   that only one wording found, one that is not sure, and one read from a picture. Ask again more
   precisely, or ask the owner to compare it with the record.

**"Not found"** means that the model found nothing, not that the documents say nothing. Try once more
with the words that such a document would use. Then leave the question open and tell the owner, who
can ask Aegis. Never fill the gap with a guess.

**Contradictions** are for the owner to resolve. Name both answers.

## What happens to an answer

Nothing from the documents goes into this repository, its issues, pull requests or Artifacts, unless
the owner releases that answer. This includes values, names of files, headings and hints such as
"the documents confirm it". The check `cui` cannot notice it. Each answer states the markings of
its page and document. No marking does not mean that it is public. Once released, it goes into
`hardware/` or a decision like any other fact.

If a part of a document reaches you anyway, stop, do not repeat it, and tell the owner.

## How it is kept apart

`tools/ask_documents.py` runs the model server and the Pi harness together in a sandbox (`bwrap`)
that has no network besides its own loopback, and sees neither our files nor the private folder. It
hands the pages in through a pipe. `tools/ask_inside.py` refuses to start if it finds any other
network interface. Pi has no tools, saves no session and knows no other model. The sandbox may use
at most 4 GB of memory, and disappears with everything in it when the command ends.

Do not open the documents in a T3 Code thread, not even one that uses the local model. T3 Code lets
a cloud model write titles from messages, and other agents can read the thread.

The model is Neutrino-2 by Fermion Research, in `/home/agents/.local/share/local-model/`. Its license
is free for research, education and small organizations. A commercial use has to be registered, and
a larger organization needs a paid license after 30 days.

`work/` in the private folder has the scripts that turned the documents into numbered pages of text.
They print only counts. If the owner adds a document, run them again and look at nothing else.
