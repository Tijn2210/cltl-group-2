# group2chatbot: the day interviewer

This module has a conversational agent, the **day interviewer**, that asks a user about their day and stores the answers as a structured description of the events of that day. The collected day can be evaluated against a GOLD day with the [`task_evaluation`](../../../task_evaluation/README.md) module.

The original day interviewer is a simple baseline: the dialogue is scripted and asks questions in a predefined order. For our group project, we implemented an adaptive dialogue strategy that aims to find a balance between the completeness of the hour-by-hour approach and the efficiency of the part-of-day approach.

| File | Contents |
| --- | --- |
| `day_interviewer.py` | The original `DayInterviewer` agent and a command line interface |
| `day_interviewer.ipynb` | Notebook that runs the original agent in a chat window, with both strategies, and compares the collected days |
| `part_action_interviewer.py` | Our adaptive part-action interviewer and a command line interface |
| `part_action_interviewer.ipynb` | Notebook that runs our agent in a chat window and shows the collected day |
| `chat_window.py` | A chat window for Jupyter notebooks with `ipywidgets` |
| `day_statistics.py` | Statistics of a day file |

## The day descriptions

A day is a JSON file with the events `event1`, `event2`, ... and the `coreference_chains` of the people in the events, as in the examples in `data/example_days`. Each event has the following fields:

* `event_type` (e.g. `meal`, `travel`, `work`), `event_label` and `description`
* `human_turn`: a list with the turns of the user about the event, each turn with its number in the conversation and the utterance, e.g. `{"turn_id": 10, "utterance": "I woke up to my phone alarm."}`
* `agent_turn`: only in the collected days, a list with the questions of the agent about the event in the same structure, e.g. `{"turn_id": 9, "utterance": "What did you do at 7 o'clock?"}`. The example days have no conversation with an agent, their turns are numbered in the order of the events.
* the roles of the event: `who`, `what`, `with_what` and `with_whom` (lists of values), `where` (a list of places from the most specific to the most general, e.g. `["kitchen", "her flat", "Amsterdam", "Netherlands", "Europe"]`), `when` (a list from the most specific to the most general time, e.g. `["07:30", "half past seven", "7 o'clock", "early in the morning", "morning"]`) and `how_long` (minutes)

In some of the example days, a role has the value `<PHOTO>`: the value is shown on a photo in `data/example_days/photos` and the GOLD value is given in the `photo` field of the event.

Each coreference chain is an entity (a person, group or animal) with the mentions of that entity in the `who` and `with_whom` roles of the events.

Our interviewer uses the same general JSON structure as the original day interviewer, allowing the collected days to be evaluated using the existing task evaluation module.

## How the day interviewer works

The original agent first asks for the name of the user, the pronoun to use and the town and country where the user lives, and then asks about the day with one of two strategies.

**Hour by hour** (the default of the original agent): the agent asks at what hour the day started and then what the user did at each hour. After the answer, it asks follow-up questions for the details that the user did not mention yet: with whom, what, with what, where, when exactly and for how long. An LLM decides which details were already mentioned and fills the roles of the event from all the answers, with events from the example days as examples. After each event, the agent moves on to the hour after the end of the event, until the user stops or the day is over. With `ask_all=True` (or `--ask-all`), the agent asks every follow-up question, also when the user already mentioned the detail.

**Part of the day** (`part_of_day=True` or `--part-of-day`): the agent only asks what the user did in the morning, in the afternoon and in the evening. The LLM extracts all the activities from each answer as events in temporal order, using only what the user said. Without follow-up questions, a start time or duration that is not given is left out: `when` only has the part of the day and `how_long` is `null`. This minimises the number of turns, but fewer roles are filled.

**Part-action** (our approach): the agent combines the part-of-day strategy with adaptive follow-up questions for individual events. Instead of asking the three introductory questions separately, the agent combines them into a single question and asks follow-up questions if any of the information is missing.

The agent then asks open-ended questions about the different parts of the day. The LLM extracts the activities mentioned by the user, after which the agent asks follow-up questions for relevant missing information about each activity.

Our approach uses the following additions to the original day interviewer:

* **Slot prioritisation**: activities are classified into one of ten predefined categories. For each category, the roles are assigned different priorities based on how relevant we consider them to be for that type of activity. These categories are used for question selection and are independent of the event types stored in the final JSON file.
* **Dynamic slot assessment**: the LLM distinguishes between mentioned, inferred, missing and irrelevant slots. After each answer, the slots are reassessed, since a single answer may provide information for multiple slots.
* **Adaptive follow-up questions**: the agent decides which question to ask next based on the priorities and the current status of the slots. The questions are generated by the LLM based on the information already collected.
* **Context of previous events**: previously collected events are provided to the LLM to support the interpretation of new information, including temporal reasoning and coreference.
* **Separate LLM functions**: the interviewer distinguishes between the interpretation of user answers and the generation of questions. These functions can use different models, although the same model was used for both in our final experiments.

**Photos**: in the original interviewer, when the user says to have a photo of an activity, the agent asks what is on it. As in the example days, the roles that the photo shows get the value `<PHOTO>` and their values are kept in the `photo` of the event (`note`, `fills`, `gold` and `people_in_photo`).

Our interviewer also supports visual observations provided through the Leolani platform. The agent can use these observations to identify possible activities and ask the user about them, rather than only relying on the user's verbal description of the image.

The collected day is saved as a JSON file. The original interviewer uses the strategies `hour_by_hour` and `part_of_day` in its filenames, while our interviewer uses `part_actions`.

## Running the day interviewer

The agent needs a running llama.cpp server, see the [installation in the main README](../../../README.md#1-start-the-llm-backend):

```bash
llama-server -hf mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M --port 8082 -c 8192
```

This is the model used for both question generation and slot interpretation in our final experiments.

### In a notebook

Open `part_action_interviewer.ipynb` to run our agent. It connects to the llama.cpp server, shows the conversation in a chat window and allows the collected day to be inspected.

Make sure that the server URLs and model settings in the notebook correspond to the running llama.cpp server. For our final experiments, both LLM functions used the server at `http://localhost:8082/v1`.

The original `day_interviewer.ipynb` notebook can still be used to run the hour-by-hour and part-of-day strategies. The settings at the top of the original notebook are:

* `LLAMA_CPP_URL`: the address of the llama.cpp server
* `ASK_ALL`: ask every follow-up question
* `PART_OF_DAY`: ask per part of the day instead of hour by hour

The original notebook also compares a day collected hour by hour with a day collected per part of the day, event by event and role by role.

Click **Stop** in the chat window or type `stop` to end the conversation.

### From the command line

From the root of the repository, run our interviewer:

```bash
python -m src.cltl.group2chatbot.part_action_interviewer
```

The original day interviewer can still be run with either of its two strategies:

```bash
python -m src.cltl.group2chatbot.day_interviewer
python -m src.cltl.group2chatbot.day_interviewer --part-of-day
```

The following options are available for the original day interviewer:

| Option | Meaning |
| --- | --- |
| `--url` | the address of the llama.cpp server |
| `--examples` | the folder with the example days, `data/example_days` by default |
| `--output` | the folder in which the day is saved, `data/collected_days` by default |
| `--ask-all` | ask every follow-up question |
| `--part-of-day` | ask per part of the day instead of hour by hour |

Make sure that the URL corresponds to the port on which the llama.cpp server is running.

### Using the agent in your own code

The original day interviewer can be used as follows:

```python
from openai import OpenAI
from src.cltl.group2chatbot.day_interviewer import DayInterviewer

client = OpenAI(base_url="http://localhost:8082/v1", api_key="sk-no-key-required")
model = client.models.list().data[0].id
agent = DayInterviewer(client, model)

print(agent.start())
while not agent.done:
    print(agent.respond(input("You: ")))
```

For an example of how to initialise our part-action interviewer, see `part_action_interviewer.ipynb`.

Any agent with a `start()` method that returns the first utterance, a `respond(utterance)` method that returns the next utterance and a `done` property can be shown in the `ChatWindow` and interviewed by the [simulated user](../../../simulated_user/README.md).

### Using the agent with Leolani

Our interviewer is integrated into the Leolani platform through `InterviewLLM` in `src/cltl/llm/interview_llm.py`.

To run the interviewer as part of a Leolani deployment, follow the instructions in the [main README](../../../README.md#2a-as-a-tenant-in-a-leolani-deployment).

## The chat window

`chat_window.py` has the `ChatWindow` for Jupyter notebooks, in which the questions of the agent and the answers of the user are shown together:

```python
from src.cltl.group2chatbot.chat_window import ChatWindow

ChatWindow(agent, font_size=16).show()
```

## Statistics of a day

`day_statistics.py` gives the number of events, the number of filled roles, the number of coreference chains, the average number of mentions per chain and the unique values of `what` and `with_what` with their frequencies. The statistics are saved next to the day as `<name>_meta.json`. Pass one or more day files or folders with day files:

```bash
python -m src.cltl.group2chatbot.day_statistics data/example_days data/collected_days
```