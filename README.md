# cltl-group-2

A Leolani component that lets a large language model (LLM) act as the
conversational agent in a running Leolani deployment. It listens on the event
bus for user utterances, processes these utterances and publishes a reply as
the agent's utterance. Objects reported by an object recognition component
can also be used by the agent during the conversation.

For our group project for the Conversational AI and Robots course at Vrije
Universiteit Amsterdam, we adapted this component to use our own conversational
agent. The agent asks a user about their day and tries to reconstruct the
events of that day through conversation. Our approach builds on the original
day interviewer, combining the part-of-day strategy with adaptive follow-up
questions for individual events.

The implementation of our agent is described in the
[`group2chatbot` README](src/cltl/group2chatbot/README.md).

The LLM is not run inside this component. It is served by
[`llama-server`](https://github.com/ggml-org/llama.cpp) (llama.cpp) and called
through its OpenAI-compatible API, so any compatible model that `llama-server`
can load can be used.

The component attaches to a Leolani deployment through the message bus, as one
tenant. Nothing in the platform needs to know it exists.

## How it fits together

```
        ┌──────────────────────────┐
        │  rest of the deployment  │
        │  (chat UI, ASR, object   │
        │   recognition, ...)      │
        └───┬──────────┬───────▲───┘
            │          │       │
  cltl.topic.text_in   │   cltl.topic.text_out
   (user utterance)    │    (agent reply)
            │   cltl.topic.object_recognition
            │     (recognised objects)
            ▼          ▼       │
 ┌─────────────────────────────┴─────┐
 │ LLMService                        │
 │     InterviewLLM                  │
 │     Part-action interviewer       │
 └─────────────────┬─────────────────┘
                   │
                   ▼
           ┌──────────────┐
           │ llama-server │
           │ /v1/chat/... │
           └──────────────┘
```

The code for the Leolani integration lives in `src/cltl/llm/`:

| File           | Role                                                                                   |
|----------------|----------------------------------------------------------------------------------------|
| `api.py`       | `LLM` interface: `respond(statement, history, observations)` and `is_look_request(statement)`. |
| `llama_cpp.py` | Original `LLMImpl`: implementation that calls `llama-server` via the `openai` client. |
| `describe_objects.py` | `extract_objects()` reads the objects from an `ObjectRecognitionEvent`; `describe_objects()` turns them into a sentence such as "This looks like an office. I see a man and a window." |
| `interview_llm.py` | Connects our day interviewer to the Leolani component. |
| `service.py`   | `LLMService`: subscribes to the input topics, processes incoming events and publishes the reply. |
| `container.py` | Dependency-injection container that creates the LLM and the service and starts them. |
| `src/main.py`  | Entry point: loads the configuration, starts the container and a `/health` endpoint. |

The implementation of the day interviewer lives in `src/cltl/group2chatbot/`.

The other modules in the repository are:

| Module | Role |
|--------|------|
| [`group2chatbot`](src/cltl/group2chatbot/README.md) | The original day interviewer and our adaptive part-action interviewer. |
| [`simulated_user`](simulated_user/README.md) | A simulated user that can be interviewed by the agent. |
| [`task_evaluation`](task_evaluation/README.md) | Evaluation of the collected days against GOLD days. |
| [`emissor_evaluation`](emissor_evaluation/README.md) | Evaluation of conversations captured in EMISSOR. |
| `data/` | Example days and data used for testing and evaluation. |

## Input

The service subscribes to two topics (names are configurable, see
[Configuration](#configuration)):

| Config key     | Default topic                     | Expected payload                                                              |
|----------------|-----------------------------------|-------------------------------------------------------------------------------|
| `topic_in`     | `cltl.topic.text_in`              | `TextSignalEvent`; `payload.signal.text` is the user utterance to respond to. |
| `topic_object` | `cltl.topic.object_recognition`   | `ObjectRecognitionEvent` from `cltl-custom-object-recognition` or `cltl-custom-vlm-object-recognition` (optional). |

### Object recognition results

Events on `topic_object` provide the agent with information about recognised
objects and scenes. Two types of information can be extracted:

- the **labels** of the recognised objects (e.g. `office`, `man`, `window`);
- a **description** made by `describe_objects()`, e.g.
  `This looks like an office. I see a man, a window and glasses.` It contains
  the scene (`scene` type), the scene description (`scene_description` type)
  and the detected objects, counted.

Only annotations of type `python-type:cltl.object_recognition.api.Object` or
`python-type:cltl.vlm_object_recognition.api.Object` are read (see
`OBJECT_TYPES` in `describe_objects.py`). Leave `topic_object` empty to turn
vision off.

In our implementation, visual observations can be used to identify possible
activities and ask the user about events related to these observations.
Information from an image is used together with the information provided
by the user during the conversation.

### User utterances

In the original implementation, each utterance is sent to the LLM with
the conversation history and the objects currently seen.

In our implementation, utterances on `topic_in` are passed to the day
interviewer through `InterviewLLM`. Instead of directly generating a reply
based on the conversation history, the interviewer keeps track of the
dialogue state and the events collected so far.

The LLM is used to extract activities, fill and assess the roles of an
event, and generate questions. Based on the extracted information, the
interviewer decides which question to ask next or whether to move on to
another event.

For more details about the dialogue strategy, see the
[`group2chatbot` README](src/cltl/group2chatbot/README.md).

## Output

| Config key  | Default topic         | Payload                                                         |
|-------------|-----------------------|-----------------------------------------------------------------|
| `topic_out` | `cltl.topic.text_out` | `TextSignalEvent` with the agent's reply, annotated as spoken by the agent. |

The reply carries the scenario id of the corresponding event, so it ends up
in the same scenario (and tenant).

In addition to the replies published on the event bus, the day interviewer
saves the collected events as a structured JSON file. The collected days
can be evaluated against GOLD days using the `task_evaluation` module.

## Configuration

`config/default.config` holds the standalone defaults; `config/custom.config`
overrides them for a real deployment.

Copy `config/example_custom.config` to `config/custom.config` and adjust
the settings if needed:

```bash
cp config/example_custom.config config/custom.config
```

The relevant sections, with the configuration used for our final experiments:

```ini
[cltl.event]
implementation: kombu             # internal = in-process bus, for local testing

[cltl.event.kombu]
server: $CLTL_AMQP_URL            # broker of the deployment
exchange: cltl.combot
compression: bzip2
tenant: $CLTL_TENANT              # empty = listen to all tenants

[cltl.llm]
model: mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M
slot_model: mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M
host: http://localhost:8082
slot_host: http://localhost:8082
temperature: 0.3
topic_in: cltl.topic.text_in
topic_out: cltl.topic.text_out
topic_object: cltl.topic.object_recognition
instruction: You act as an intelligent assistant and you need to help the user with any request.
```

| Key           | Value used in our experiments | Meaning |
|---------------|-------------------------------|---------|
| `model`       | `Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M` | Model used for question generation. |
| `slot_model`  | `Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M` | Model used for activity extraction and slot interpretation. |
| `host`        | `http://localhost:8082` | Address of the llama.cpp server used for question generation. |
| `slot_host`   | `http://localhost:8082` | Address of the llama.cpp server used for slot interpretation. |
| `temperature` | `0.3` | Sampling temperature setting. |

The two models can be served separately, but for our final experiments we
used the same model and server for both.

Each key may appear only once per section; Python's `configparser` rejects
duplicates, so comment out alternatives when testing different models.

`$VAR` values are expanded when read. An unset variable is passed on as the
literal string (with only a warning), so a missing `CLTL_TENANT` makes the
component bind a queue for a tenant literally named `$CLTL_TENANT`.

## Running

Requires Python ≥ 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Start the LLM backend

The component needs a running `llama-server` (from
[llama.cpp](https://github.com/ggml-org/llama.cpp)) at the `host` in
`[cltl.llm]`. For our final experiments, we used the
`mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M` model
on `http://localhost:8082`.

Install llama.cpp (macOS; for other platforms see the llama.cpp releases):

```bash
brew install llama.cpp
```

Start the server in the background, with its output in `llama-server.log`:

```bash
nohup llama-server -hf mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M \
    --host 127.0.0.1 --port 8082 -c 8192 > llama-server.log 2>&1 &
echo $! > llama-server.pid
```

- `-hf` downloads the model from Hugging Face on the first run and caches it
  (in `~/Library/Caches/llama.cpp` on macOS), so the first start takes a while.
- `nohup` keeps the server running after the terminal is closed.
- The port must match `host` and `slot_host` in `[cltl.llm]` when using the
  same server for both models.

Wait until the model is loaded; `/health` returns `{"status":"ok"}` once it is
ready (and HTTP 503 while loading):

```bash
until curl -sf http://localhost:8082/health; do sleep 2; done; echo
tail -f llama-server.log          # to follow the server output (Ctrl-C to stop following)
```

Check that it answers:

```bash
curl -s http://localhost:8082/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":20}'
```

Stop the server when you are done:

```bash
kill $(cat llama-server.pid) && rm llama-server.pid
```

To use a different model, start `llama-server` with another `-hf` model
and change the corresponding model name in `[cltl.llm]`;
the server always uses the model it was started with.

### 2a. As a tenant in a Leolani deployment

Make sure the deployment's broker is running and reachable (e.g. the
`servers/broker` and `servers/eliza` stacks of a cltl-apps checkout). Then,
with the virtual environment active and `config/custom.config` configured:

```bash
CLTL_AMQP_URL=amqp://USERNAME:PASSWORD@127.0.0.1:5672/ CLTL_TENANT=tenant-a \
    python src/main.py
```

- `CLTL_AMQP_URL` is the broker of the deployment, as seen from outside its
  Docker network. Replace the example credentials with those of your deployment.
- `CLTL_TENANT` is the tenant this component serves. It then only receives
  events of `tenant-a`, and its replies only reach that tenant. Left empty, it
  would respond to every tenant on the exchange.

Both are read from `config/custom.config`, which sets
`[cltl.event] implementation: kombu`. `main.py` serves a `/health` endpoint on
port **8012** (`curl http://localhost:8012/health` → `OK`). Opening and closing
scenarios is not its job; that is done by the deployment's own `cltl-context`.

Make sure no other agent (e.g. eliza) answers on the same tenant at the same
time, or the user will get two replies to every utterance. Also run only one
`src/main.py` per tenant, for the same reason. To give the agent vision, also
run `cltl-custom-object-recognition` or `cltl-custom-vlm-object-recognition` on
the same tenant.

After changing the code or the configuration, restart `src/main.py`.

### 2b. Standalone

Without `config/custom.config`, `config/default.config` uses the in-process
event bus (`[cltl.event] implementation: internal`). The component then starts
but receives no events; this is only useful to check that it starts.

The day interviewer itself can also be run without a Leolani deployment,
either in a notebook or from the command line. With the llama.cpp server
running, open `src/cltl/group2chatbot/part_action_interviewer.ipynb` or run:

```bash
python -m src.cltl.group2chatbot.part_action_interviewer
```

See the [`group2chatbot` README](src/cltl/group2chatbot/README.md) for more
details.

## Evaluation

The collected days can be evaluated against GOLD days using the
[`task_evaluation`](task_evaluation/README.md) module. The agent can also
be tested with a simulated user using the
[`simulated_user`](simulated_user/README.md) module.

The experimental data used for our final evaluation is submitted separately
with the group report.