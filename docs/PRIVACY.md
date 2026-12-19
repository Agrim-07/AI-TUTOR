# Privacy

## Default: everything stays on your computer

With the default settings (`MODEL_PROVIDER=ollama`, no `openai:` ids in `config/model_router.yaml`) every
model runs locally through Ollama, and all data is stored in `data/` on this machine:

- profile
- uploaded syllabi and books
- answers
- notes
- PDFs

Nothing is sent anywhere.

- **Per user:** uploads and learning records are keyed by user and subject. They are never shared across
  users. The repository layer enforces this, and tests prove it.
- **Never used for training:** uploads, answers and generated notes are never used to train or
  fine-tune any model.
- **Deletable:** deleting a user removes all of their rows and their uploaded files.
- **Untrusted content:** fetched pages and uploaded documents are treated as untrusted data, never as
  instructions.

## ⚠ When a hosted provider is enabled, data leaves the machine

Hosted (cloud) models are **off by default**. They are enabled only when **you** do one of these:

- set `MODEL_PROVIDER=openai_compatible` and an `OPENAI_API_KEY` in `.env`, or
- write an `openai:<model>` id into `config/model_router.yaml` for some role.

When either is true, the text of every request for the affected steps (jobs) is sent to that
provider and processed on its servers under **its** terms and retention policy. Depending on which jobs
you route, that can include:

| Job | What is sent |
|---|---|
| teaching | the topic, a short profile summary (course or exam, goal, deadline, prior knowledge) |
| assessment | the check question, its key ideas and **your answer** |
| deep analysis / topic extraction | **text of your uploaded syllabus** |
| topic matching | the topic you typed and the list of your syllabus topics |
| routing (claims) | the teaching text written for you |
| embedding | the topic you typed and your syllabus topic names |

How you're told:

1. A **startup log warning**: `DATA LEAVES THIS MACHINE: these jobs use hosted models: {...}`.
2. An **orange banner in the web app** that names the affected jobs.
3. `GET /api/health` returns `hosted_jobs`.

What the app does to limit exposure:

- It sends no user id, email or name to the provider. The profile summary in prompts holds only study
  context.
- It stores the API key only in `.env` (gitignored). The key travels only in the `Authorization` header
  and is never logged. Error messages never include the provider's response body.
- It lets you keep sensitive jobs local while hosting others. Each role is routed separately, so for
  example `embed: ollama:nomic-embed-text` can stay local.

Uploads and answers are still **never used by this app** for training. Whether a hosted provider keeps or
trains on API traffic is set by your account with that provider: check its data-usage settings before
you enable it.

## AWS (Bedrock, DynamoDB, S3)

- These are used only when explicitly configured.
- Credentials come only from the standard boto3 credential chain. The app never stores them.
- Bedrock is also a hosted provider, and the same notice applies once it is wired in (Stage 11).
