"""A partly scripted conversational agent that asks a user about their day, by part of the day.

Per part of the day (morning, afternoon, evening):
 1-  The agent asks what the user did in that <part>
 2- The slot LLM (llama.cpp) lists the separate actions in the answer, in temporal order.
 3- The agent goes through that list one action at a time: it asks the follow-up questions for the slots that are still
    unknown (with whom, what, with what, where, when, for how long). If the user mentions a photo of the action, the
    agent asks what is on it, as in the original interviewer.
    
    ---- LATER ADAPT TO GET THE INFORMATION FROM THE VLM AND CONNECT THAT INFO, NOT ONLY ASK TO DESCRIBE EVERYTHING----------------
    
    
 4-  When the list is empty, the agent asks "Did you do anything else in the <part>?". If the user says yes, the new
    actions are added to the list and the agent goes through them. If the user says no, it moves to the next part.

For the task of slot filling and the one of responding, two differebt LLMs are used: 
 - the slot LLM (e.g. Qwen2.5-7B) lists the actions and fills the slots, always with temperature 0 and a JSON schema;
 - the writer LLM (Ministral 3B Instruct) only phrases the replies. The scripted policy decides WHAT to say (the
   instruction, e.g. "ask: Who were you with?"), the writer says it in a warm and personal way with a short reaction to
   the last answer. If the writer fails or leaves out the question, the scripted question is used.
   
   

Start two llama.cpp servers:

    llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8081 -c 4096
    llama-server -hf mistralai/Ministral-3-3B-Instruct-2512-GGUF --port 8080 -c 2048

!! run the agent from the root of the project:

    python -m src.cltl.group2chatbot.part_action_interviewer

Type 'stop' at any moment to end the conversation and save the day. Use --plain to run without the writer LLM.
"""
import argparse
import glob
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime

from openai import OpenAI

from cltl.group2chatbot.day_statistics import make_turn, get_utterances, get_role_values, PHOTO_PLACEHOLDER


SLOT_URL = "http://localhost:8082/v1"
WRITER_URL = "http://localhost:8082/v1"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EXAMPLE_DAYS = os.path.join(PROJECT_ROOT, "data", "example_days")
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "data", "collected_days")

STOP_WORDS = {"stop", "quit", "exit", "bye", "goodbye", "done", "end", "finish", "finished", "the end",
              "that's all", "that is all", "enough", "stop please", "please stop", "i want to stop"}
#The answer to "Did you do anything else in the ...?" that means no
NO_ANSWER = re.compile(r"(no|nope|nah|not really|nothing( else)?|that'?s (all|it)|i don'?t think so)( thanks| thank you)?")

PARTS_OF_THE_DAY = ["morning", "afternoon", "evening"]

# The slots the agent asks for when the user did not mention them, in the order of asking
SLOT_ORDER = ["with_whom", "what", "with_what", "where", "start_time", "how_long"]
LIST_SLOTS = ["what", "with_what", "with_whom", "where"]
NOT_OTHERS = {"alone", "nobody", "no one", "none", "myself", "herself", "himself", "themselves", "themself", "self"}

# Slot priority per activity category (1 = highest, 6 = lowest)
SLOT_PRIORITY = {
    "waking_up": {
        "start_time": 1,
        "where": 2,
        "with_what": 3,
        "how_long": 4,
        "with_whom": 5,
        "what": 6
    },
    "sleeping": {
        "start_time": 1,
        "how_long": 2,
        "where": 3,
        "with_whom": 4,
        "with_what": 5,
        "what": 6
    },
    "personal_care": {
        "start_time": 1,
        "how_long": 2,
        "where": 3,
        "with_what": 4,
        "what": 5,
        "with_whom": 6
    },
    "food_and_drink": {
        "what": 1,
        "with_whom": 2,
        "where": 3,
        "start_time": 4,
        "how_long": 5,
        "with_what": 6
    },
    "transport": {
        "where": 1,
        "with_what": 2,
        "start_time": 3,
        "how_long": 4,
        "with_whom": 5,
        "what": 6
    },
    "work_and_education": {
        "what": 1,
        "with_whom": 2,
        "where": 3,
        "start_time": 4,
        "how_long": 5,
        "with_what": 6
    },
    "social": {
        "with_whom": 1,
        "what": 2,
        "where": 3,
        "how_long": 4,
        "start_time": 5,
        "with_what": 6
    },
    "leisure_and_sports": {
        "what": 1,
        "how_long": 2,
        "where": 3,
        "start_time": 4,
        "with_whom": 5,
        "with_what": 6
    },
    "daily_tasks": {
        "what": 1,
        "where": 2,
        "with_what": 3,
        "how_long": 4,
        "start_time": 5,
        "with_whom": 6
    },
    "other": {
        "with_whom": 1,
        "what": 2,
        "with_what": 3,
        "where": 4,
        "start_time": 5,
        "how_long": 6
    }
}

INFERENCE_RULES = """
    Use explicit information and reasonable common-sense inferences.
    Prefer information provided by the user over inferred information.

    - Infer tools, objects and locations when they are strongly
    associated with the activity or its context.
    - Infer additional details from information provided in later answers.
    - Make reasonable common-sense assumptions when information
    is strongly implied by the activity or conversation.
    - Infer start times and durations when sufficient temporal
    information is available.
    - Do not assume that consecutive activities happen immediately
    after each other.
    - Estimate start times when activities naturally follow
    each other and a significant gap is unlikely.
    - Prefer asking about start times when there may have been
    a significant gap or a change of location.
    - Prefer asking when multiple significantly different
    answers are equally plausible.
    - Do not confuse what an activity was about with the tools used.
    - Do not infer values that contradict the user's answers.

    Examples:
    - Waking up usually takes place in a bedroom.
    - Cycling implies a bicycle.
    - Taking a shower implies a shower and a bathroom.
    - Eating soup usually implies a bowl and spoon.
    - Having breakfast does not specify which food was eaten.
    - Gaming does not imply a PC or console.
"""

# When the user mentions a photo of an action, the agent asks what is on it. The roles that can be seen on the photo
# get the value <PHOTO> and their values are kept in the photo of the event, as in the example days
PHOTO_WORDS = re.compile(r"\b(photos?|pictures?|pics?|snapshots?|selfies?)\b", re.IGNORECASE)
PHOTO_QUESTION = "You mentioned a photo. Could you describe what is on it: who and what can be seen, and where was it taken?"
PHOTO_ROLES = ["what", "with_what", "with_whom", "where"]

QUESTIONS = {
    "with_whom": "Who were you with?",
    "what": "What did it involve? For example, what did you eat, make, read or talk about?",
    "with_what": "What did you use for it, such as tools, devices or a vehicle?",
    "where": "Where were you?",
    "start_time": "At what time did you start?",
    "how_long": "How long did it take?",
}

SLOT_KEYWORDS = {
    "with_whom": ["who", "with whom", "alone", "anyone", "company"],
    "what": ["what"],
    "with_what": ["use", "tool", "device", "vehicle"],
    "where": ["where", "place", "location"],
    "start_time": ["time", "when", "start"],
    "how_long": ["how long", "take", "minutes", "hours", "duration"],
}


NUMBER_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
MINUTE_WORDS = {5: "five", 10: "ten", 15: "quarter", 20: "twenty", 25: "twenty-five", 30: "half"}
# (hour before which the part applies, phrase, part of the day), as used in the example days
PARTS_OF_DAY = [(5, "in the middle of the night", "night"),
                (9, "early in the morning", "morning"),
                (11, "in the morning", "morning"),
                (12, "late in the morning", "morning"),
                (13, "around noon", "midday"),
                (15, "early in the afternoon", "afternoon"),
                (17, "late in the afternoon", "afternoon"),
                (19, "early in the evening", "evening"),
                (21, "in the evening", "evening"),
                (24, "late in the evening", "evening")]


## TIME
def spoken_time(hour, minute):
    """The time as it is spoken, e.g. 'quarter to six', or None on the hour."""
    if minute == 0:
        return None
    if minute <= 30:
        words = MINUTE_WORDS.get(minute, f"{minute} minute{'s' if minute > 1 else ''}")
        return f"{words} past {NUMBER_WORDS[hour % 12]}"
    words = MINUTE_WORDS.get(60 - minute, f"{60 - minute} minute{'s' if 60 - minute > 1 else ''}")
    return f"{words} to {NUMBER_WORDS[(hour + 1) % 12]}"

def nearest_hour(hour, minute):
    """The nearest hour on a 12 hour clock, half past rounds down as in the example days."""
    return (hour + (1 if minute > 30 else 0)) % 12 or 12

def make_when(start_time):
    """The 'when' slot: e.g. ['05:45', 'quarter to six', "6 o'clock", 'early in the morning', 'morning']."""
    hour, minute = [int(part) for part in start_time.split(":")]
    when = [start_time]
    if spoken_time(hour, minute):
        when.append(spoken_time(hour, minute))
    when.append(f"{nearest_hour(hour, minute)} o'clock")
    for before, phrase, part in PARTS_OF_DAY:
        if hour < before:
            when.extend([phrase, part])
            break
    return when

# A name after e.g. 'my name is', anywhere in the answer: the phrase is matched in any case, the name has capitals
NAME_PATTERN = re.compile(r"\b(?i:my name is|i am|i'm|this is|call me|it's|it is)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?)")

def parse_name(text):
    """The name in an answer such as 'Henk', 'My name is Henk' or 'Hi! I'm Henk, nice to meet you.'. Without such a
    phrase, the first words of the answer are taken."""
    match = NAME_PATTERN.search(text)
    if match:
        return match.group(1)
    return " ".join(re.findall(r"[\w'-]+", text)[:3]) or "the user"


## EXAMPLES
def load_example_days(folder):
    days = []
    for file in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(file) as json_file:
            days.append(json.load(json_file))
    return days

def get_events(day):
    return [event for key, event in day.items() if key.startswith("event")]

def get_human_turns(event):
    """The utterances of the user about an event, without the empty answers to skipped questions."""
    return [utterance for utterance in get_utterances(event, "human_turn") if utterance]

def get_event_types(days):
    return sorted({event["event_type"] for day in days for event in get_events(day)})

def get_example_prompts(days, nr_of_examples=3):
    """Events from the example days as examples of the slots the LLM should fill: the human turn and the slots.
    Events with a person, an object and a tool are taken from different days, events with a photo are skipped."""
    examples = []
    for day in days:
        for event in get_events(day):
            if "photo" not in event and event["what"] and event["with_what"] and event["with_whom"]:
                slots = {"event_type": event["event_type"], "event_label": event["event_label"],
                         "description": event["description"], "what": event["what"],
                         "with_what": event["with_what"], "with_whom": event["with_whom"], "where": event["where"],
                         "start_time": event["when"][0], "how_long": event["how_long"]}
                turns = "\n".join(f"User: {turn}" for turn in get_human_turns(event))
                examples.append(f"{turns}\nJSON: {json.dumps(slots)}")
                break
        if len(examples) == nr_of_examples:
            break
    return examples


## LLM helpers
def get_slot_schema(event_types):
    """JSON schema for the answer of the slot LLM, null means that the user did not say anything about the slot."""
    string_list = {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]}
    properties = {"event_type": {"type": "string", "enum": event_types},
                  "event_label": {"type": "string"},
                  "description": {"type": "string"},
                  "what": string_list, "with_what": string_list, "with_whom": string_list, "where": string_list,
                  "start_time": {"anyOf": [{"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"}, {"type": "null"}]},
                  "how_long": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}
    return {"type": "object", "properties": properties, "required": list(properties)}

ACTIONS_SCHEMA = {
    "type": "object",
    "required": ["actions", "finished"],
    "properties": {
        "finished": {
            "type": "boolean"
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["label", "text", "category"],
                "properties": {
                    "label": {
                        "type": "string"
                    },
                    "text": {
                        "type": "string"
                    },
                    "category": {
                        "type": "string",
                        "enum": list(SLOT_PRIORITY.keys())
                    }
                }
            }
        }
    }
}

def parse_json(text):
    """Parses the JSON in the answer of the LLM, also when there is text around it."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group(0)) if match else {}

def get_with_whom_field(event):
    return "photo.gold.with_whom" if event.get("with_whom") == PHOTO_PLACEHOLDER else "with_whom"

def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "entity"


## WRITER
@dataclass
class Act:
    """What the agent wants to say, decided by the scripted policy.
    instruction: tells the writer LLM what to do, e.g. "Ask: Who were you with?"
    fallback: the scripted text, used if the writer fails or leaves out the question
    question: whether the reply must contain a question
    suffix: text added word for word after the reply, e.g. the path of the saved file"""
    instruction: str
    fallback: str
    question: bool = True
    suffix: str = ""
    slot: str = ""

class ResponseWriter:
    """Phrases the reply of the agent with a small instruct LLM (Ministral 3B), following the instruction of the policy."""

    def __init__(self, client: OpenAI, model, temperature=0.4, nr_of_turns=6):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.nr_of_turns = nr_of_turns

    def write(self, name, history, act: Act):
        """The reply for the act, or None if the writer failed."""
        #warm
        system = f"""
            You are Leolani, a friendly interviewer talking
            with {name} about their day.

            Your task is to phrase the interview planner's
            instruction naturally.

            Rules:
            - Do what the instruction says. You must ask for the same information.
                Pay attention to the verb of the instruction e.g. : what did you do, is not, how did it go.
                Never make it vaguer or more indirect than the instruction.
            - questions only about what happened in the current event, not about {name}'s feelings.
            - in some turns include a short reaction to what {name} said, maximum one sentence.
            - When visual observations are provided, use them to contextualise the question.
            - Do not introduce new topics.
            - Do not ask about feelings, opinions or motivations.
            - Keep the conversation friendly, curious and playful. Sound like a natural conversation rather than a formal interview.
                Avoid forced jokes, exaggerated reactions and repetitive phrases.
            - At most three short sentences, simple and casual. No lists, no emojis, no emdashes. 
            - Only write the words of the interviewer, no quotes and no labels.
            - Do not make assumptions or suggest answers to your own questions.
            - Ask directly for the required information without changing its meaning.
            - Replace emdashes by commas!
    
            """
        recent = "\n".join(f"{'Interviewer' if speaker == 'Agent' else name}: {text}"
                           for speaker, text in history[-self.nr_of_turns:]) or "(nothing yet)"
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=self.temperature, max_tokens=150,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content":
                            f"Conversation context:\n{recent}\n\n"
                            f"INSTRUCTION: {act.instruction}\n"
                            f"TARGET SLOT: {act.slot or 'Not applicable'}\n"
                            f"REQUIRED QUESTION: {act.fallback}\n\n"
                            "Write the next interviewer response. "
                            "Preserve the meaning of the required question."}])
            return self.clean(response.choices[0].message.content or "", act)
        except Exception as e:
            print("Could not write the reply:", e)
            return None

    @staticmethod
    def clean(text, act: Act):
        text = re.sub(r"^\s*(interviewer|agent)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
        text = " ".join(text.strip('"“” ').split())
        if not text or len(text) > 500:
            return None
        if act.question:
            if "?" not in text:
                # the writer left out the question: add the scripted one
                return f"{text} {act.fallback}"
            if text.count("?") > 1:
                text = text[:text.index("?") + 1]
        return text


class Actioninterviewer:
    def __init__(self, client: OpenAI, model, writer: ResponseWriter = None, examples_folder=EXAMPLE_DAYS,
                 output_folder=OUTPUT_FOLDER, ask_all=False):
        """Creates the agent.
        params
        client: OpenAI client for the llama.cpp server of the slot LLM
        model: the model served by that server
        writer: the ResponseWriter that phrases the replies, None to use the scripted texts
        examples_folder: folder with the example days, used for the event types and as examples for the slot LLM
        output_folder: folder in which the day is saved
        ask_all: ask every slot, also when the user already mentioned it
        """
        self.client = client
        self.model = model
        self.writer = writer
        self.output_folder = output_folder
        self.ask_all = ask_all
        self.visual_context = None
        self.pending_visual_action = None
        days = load_example_days(examples_folder)
        if not days:
            raise ValueError(f"No example days found in {examples_folder}")
        self.event_types = get_event_types(days)
        self.examples = get_example_prompts(days)
        self.schema = get_slot_schema(self.event_types)

        # changed for standard intro
        self.state = "introduction"
        self.name = ""
        self.pronoun = ""
        self.home = ""

        # the index in PARTS_OF_THE_DAY of the part of the day the agent asks about
        self.part = 0

        # the last reply of the agent and its turn number, and the turns of the conversation for the writer
        self.question = ""
        self.turn_id = 0
        self.question_id = 0
        self.history = []

        # the question about the part of the day (or "anything else?") and the answer with the actions in it
        self.part_question = ""
        self.part_question_id = 0
        self.part_answer = ""
        self.part_turn_id = 0

        # the actions still to go through, the current action and the labels of all the actions in this part
        self.actions = []
        self.action = None
        self.part_labels = []

        # whether the next question is the first one about the current action
        self.announce = False

        # the turns about the current action as (speaker, turn_id, utterance), starting with the part of day turns
        self.turns = []
        self.pending_slots = []

        ###
        self.current_slot = None
        self.slot_attempts = {}
        self.slot_statuses = {}
        ###

        # the description of the photo of the current action by the user and what the slot LLM got from it
        self.photo_description = None
        self.photo = None
        self.day = {}
        self.path = None

    @property
    def done(self):
        return self.state == "done"

    @property
    def part_name(self):
        return PARTS_OF_THE_DAY[self.part]

    ## Talking
    # def start(self):
    #     self.turn_id = 1
    #     return self.speak(Act(
    #         "Greet the user, say you would like to hear about their day, part by part, and that they can type 'stop' "
    #         "at any time. Then ask for their name.",
    #         "Hi! I would like to hear about your day, part by part. You can type 'stop' at any time. What is your name?"))

    def start(self):
        self.turn_id = 1
        return self.speak(Act(
            "",
            "Hi! I'm Leolani. I'd love to hear about your day! "
            "You can type 'stop' at any time. "
            "Before we start, could you tell me your name, "
            "your pronouns and where you live (city and country)?"))

    def speak(self, act: Act):
        """Lets the writer phrase the act, or takes the scripted text, and remembers it as the last question."""
        text = self.writer.write(self.name or "the user", self.history, act) if self.writer and act.instruction else None
        text = (text or act.fallback) + (" " + act.suffix if act.suffix else "")
        self.question = text
        self.history.append(("Agent", text))
        return text

    def respond(self, utterance):
        """Takes the answer of the user and returns the next question or the closing of the conversation."""
        utterance = utterance.strip()
        # the answer of the user is the next turn, the reply of the agent the turn after it
        self.turn_id += 1
        self.history.append(("User", utterance))
        if utterance.lower().strip(".! ") in STOP_WORDS:
            act = self.finish()
        else:
            act = getattr(self, f"_on_{self.state}")(utterance)
        reply = self.speak(act)
        self.turn_id += 1
        return reply


    def respond_to_photo(self, observations):
        """Generate a question based on visual observations."""

        if not observations or self.state not in {"part", "more"}:
            return None

        # Handle dictionary output
        if isinstance(observations, dict):
            visual_context = json.dumps(
                observations,
                ensure_ascii=False
            )

            activity = observations.get("activity", "an unknown activity")

        # Handle list output
        elif isinstance(observations, list):
            visual_context = ". ".join(
                json.dumps(item, ensure_ascii=False)
                if isinstance(item, dict)
                else str(item)
                for item in observations
            )

            activity = "an activity suggested by the image"

        else:
            visual_context = str(observations)
            activity = "an activity suggested by the image"

        # Store the visual observations for later event extraction
        self.visual_context = visual_context

        self.pending_visual_action = {
            "label": activity,
            "text": f"Possible activity shown in photo: {activity}",
            "category": "other"
        }

        self.state = "visual_confirm"

        instruction = (
            f"The user shared a photo. The visual system detected: "
            f"{visual_context}. "
            f"This may indicate {activity}. "
            "Briefly acknowledge what is visible in the photo. "
            "Ask one natural, context-specific question to clarify "
            "what the user was doing during this activity. "
            "Do not ask for information the user already provided. "
            "Do not assume that the person in the image is the user. "
            "Do not assume the time, location or people involved."
        )

        self.turn_id += 1
        self.question_id = self.turn_id

        return self.speak(Act(
            instruction,
            "Could you tell me what you were doing in this photo?"
        ))

    def _on_visual_confirm(self, utterance):

        answer = utterance.lower()

        if any(word in answer for word in ["yes", "yeah", "yep", "correct"]):

            self.part_question = self.question
            self.part_question_id = self.question_id
            self.part_answer = utterance
            self.part_turn_id = self.turn_id

            self.pending_visual_action["text"] += (
                f". User confirmation: {utterance}"
            )

            self.actions.insert(0, self.pending_visual_action)
            self.pending_visual_action = None

            return self.next_action()

        else:

            self.pending_visual_action = None
            self.visual_context = None

            self.state = "part"

            return Act(
                "Ask the user what activity was actually happening.",
                "What were you doing when this photo was taken?"
            )


    """
    def respond_to_photo(self, observations):
        

        if not observations or self.state not in {"part", "more"}:
            return None

        visual_context = ". ".join(observations)

        instruction = (
            f"The user shared a photo. The visual system detected: "
            f"{visual_context}. "
            "Briefly describe what is visible and ask what activity "
            "the user was doing when the photo was taken. "
            "Do not assume the activity, time or people involved."
        )

        self.turn_id += 1
        self.question_id = self.turn_id

        return self.speak(Act(
            instruction,
            "Could you tell me what you were doing in this photo?"
        ))
    """

    ## Getting to know the user
    # def _on_name(self, utterance):
    #     self.name = parse_name(utterance)
    #     self.state = "pronoun"
    #     return Act(f"Say it is nice to meet {self.name}. Then ask clearly which pronouns {self.name} would like you to "
    #                f"use for them in your notes about their day. Name all three options: he/him, she/her or they/them.",
    #                f"Nice to meet you, {self.name}! Which pronouns should I use for you in my notes: "
    #                f"he/him, she/her or they/them?",
    #                keywords=("she", "they"))
         
         
    # def _on_pronoun(self, utterance):
    #     words = set(re.findall(r"[a-z]+", utterance.lower()))
    #     self.pronoun = "her" if words & {"she", "her"} else "his" if words & {"he", "him", "his"} else "their"
    #     self.state = "home"
    #     return Act("Thank them. Then ask where they live, the town and the country.",
    #                "Where do you live? Please give the town and the country.")

    # def _on_home(self, utterance):
    #     self.home = utterance.strip(" .") or "unknown"
    #     return self.ask_part(0)

    def extract_personal_details(self, utterance):
        """Extract personal details using the slot LLM."""

        instruction = """
            Extract personal details from the user's answer.
            - name: the user's name
            - pronoun: possessive pronoun (his, her or their)
            - home: city and country of residence

            Infer the country from the city if unambiguous.
            Never override an explicitly provided country.
            Return null for missing information.
            """

        schema = {
            "type": "object",
            "required": ["name", "pronoun", "home"],
            "properties": {
                "name": {"type": ["string", "null"]},
                "pronoun": {"enum": ["his", "her", "their", None]},
                "home": {"type": ["string", "null"]}
            }
        }

        missing = [
            field for field in ["name", "pronoun", "home"]
            if not getattr(self, field)
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content":
                    f"Requested information: {', '.join(missing)}\n"
                    f"User answer: {utterance}"}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "introduction",
                    "schema": schema
                }
            }
        )

        return parse_json(response.choices[0].message.content)


    def _on_introduction(self, utterance):
        """Collect and validate personal details."""

        details = self.extract_personal_details(utterance)

        # only accept a name mentioned by the user
        name = details.get("name")

        if not self.name and name and name.lower() in utterance.lower():
            self.name = name

        # only accept explicitly mentioned pronouns
        words = set(re.findall(r"[a-z]+", utterance.lower()))

        if not self.pronoun:
            if words & {"he", "him", "his"}:
                self.pronoun = "his"
            elif words & {"she", "her", "hers"}:
                self.pronoun = "her"
            elif words & {"they", "them", "their"}:
                self.pronoun = "their"

        # store the home location
        if not self.home and details.get("home"):
            self.home = details["home"]

        # ask for missing information
        missing = []

        if not self.name:
            missing.append("your name")
        if not self.pronoun:
            missing.append("your pronouns")
        if not self.home:
            missing.append("where you live (city and country)")

        if missing:
            return Act("", f"Could you tell me {' and '.join(missing)}?")

        return self.ask_part(0)

    ## Asking for the actions per part of the day
    def ask_part(self, part):
        if part >= len(PARTS_OF_THE_DAY):
            return self.finish()
        self.state = "part"
        self.part = part
        self.part_labels = []
        self.question_id = self.turn_id + 1
        name = self.part_name
        if part == 0:
            return Act(
                "",
                f"Nice to meet you, {self.name}! "
                "I'd love to hear about your day. "
                "Let's start at the beginning. "
                "What time did you wake up, and what did you do afterwards?"
            )
        else:
            instruction = f"Say you will move on to the {name}. Ask what {self.name} did in the {name}."
        return Act(instruction, f"What did you do in the {name}?")

    def ask_more(self):
        self.state = "more"
        self.question_id = self.turn_id + 1
        name = self.part_name
        return Act(f"You have been through everything {self.name} told about the {name}. "
                    f"Ask whether {self.name} did anything else in the {name}.",
                    f"Did you do anything else in the {name}?")

    def _on_part(self, utterance):
        return self.take_answer(utterance, more=False)

    def _on_more(self, utterance):
        if NO_ANSWER.fullmatch(utterance.lower().strip(" .!,")):
            return self.ask_part(self.part + 1)
        return self.take_answer(utterance, more=True)

    def take_answer(self, utterance, more):
        """Extract activities and determine whether
        the current part of the day is finished."""

        self.part_question = self.question
        self.part_question_id = self.question_id
        self.part_answer = utterance
        self.part_turn_id = self.turn_id

        self.actions, finished = (
            self.extract_actions() if utterance else ([], False)
        )

        if self.actions:
            return self.next_action()

        if finished:
            return self.ask_part(self.part + 1)

        self.state = "more"
        self.question_id = self.turn_id + 1

        return Act(
            f"Encourage the user to elaborate on what "
            f"they did in the {self.part_name}.",
            f"Could you tell me a bit more about "
            f"what you did in the {self.part_name}?"
        )

    ## Going through the actions
    def next_action(self):
        """Starts with the next action on the list, or asks if there is anything else when the list is empty."""
        if not self.actions:
            return self.ask_more()
        self.action = self.actions.pop(0)

        ###
        self.slot_attempts = {}
        self.current_slot = None
        self.slot_statuses = {}
        ###

        self.part_labels.append(self.action["label"])
        self.turns = [("Agent", self.part_question_id, self.part_question), ("User", self.part_turn_id, self.part_answer)]
        self.photo_description = None
        self.photo = None
        self.announce = True

        statuses = {} if self.ask_all else self.get_slot_statuses()

        category = self.action.get("category", "other")
        priorities = SLOT_PRIORITY.get(category, SLOT_PRIORITY["other"])

        self.pending_slots = sorted(
            [
                slot for slot in SLOT_ORDER
                if statuses.get(slot, "missing") == "missing"
            ],
            key=lambda slot: priorities[slot]
        )

        return self.ask_next()

    def make_act(self, question, instruction, slot=""):
        self.question_id = self.turn_id + 1
        label = self.action["label"]
        if self.announce:
            self.announce = False
            return Act(f"Tell {self.name} you would now like to hear a bit more about '{label}'. Then {instruction}",
                    f"Let's talk a bit more about {label}. {question}", slot=slot)
        return Act(f"This is about '{label}'. {instruction[0].upper()}{instruction[1:]}", question, slot=slot)
    
    def ask_next(self):
        """Asks about the photo if the user has a photo of the action, otherwise the next slot."""
        if self.photo_description is None and self.has_photo():
            self.state = "photo"
            return self.make_act(PHOTO_QUESTION, f"ask {self.name} to describe what is on the photo they mentioned: "
                                    f"who and what can be seen, and where it was taken.")
        return self.ask_slot()

    def _on_photo(self, utterance):
        self.turns.append(("Agent", self.question_id, self.question))
        self.turns.append(("User", self.turn_id, utterance))
        self.photo_description = utterance
        if utterance:
            self.photo = self.describe_photo()
            # the roles that can be seen on the photo are not asked anymore
            self.pending_slots = [slot for slot in self.pending_slots if slot not in self.photo["fills"]]
        return self.ask_slot()

    def ask_slot(self):
        if not self.pending_slots:
            return self.save_action()

        self.state = "slot"

        slot = self.pending_slots[0]
        self.current_slot = slot

        # track how often the slot has been asked
        self.slot_attempts[slot] = self.slot_attempts.get(slot, 0) + 1

        question = QUESTIONS[slot]

        return self.make_act(question, f"ask: {question}", slot)

    def _on_slot(self, utterance):
        self.turns.append(("Agent", self.question_id, self.question))
        self.turns.append(("User", self.turn_id, utterance))

        statuses = self.get_slot_statuses()

        category = self.action.get("category", "other")
        priorities = SLOT_PRIORITY.get(category, SLOT_PRIORITY["other"])

        photo_fills = self.photo["fills"] if self.photo else []

        self.pending_slots = sorted(
            [
                slot for slot in SLOT_ORDER
                if statuses.get(slot, "missing") == "missing"
                and self.slot_attempts.get(slot, 0) < 2
                and slot not in photo_fills
            ],
            key=lambda slot: priorities[slot]
        )

        return self.ask_next()

    # def _on_slot(self, utterance):
    #     self.turns.append(("Agent", self.question_id, self.question))
    #     self.turns.append(("User", self.turn_id, utterance))

    #     # Check which slots have now been answered
    #     mentioned = self.get_mentioned_slots()

    #     # Remove answered slots or slots that have been asked twice
    #     self.pending_slots = [
    #         slot for slot in self.pending_slots
    #         if not mentioned.get(slot, False)
    #         and self.slot_attempts.get(slot, 0) < 2
    #     ]

    #     return self.ask_next()


    def save_action(self):
        self.add_event()
        return self.next_action()

    def add_event(self):
        """Fills the slots of the action from the answers so far, adds it to the day and saves the day."""
        event = self.make_event(self.fill_slots())
        self.day[f"event{len(self.day) + 1}"] = event
        self.turns = []
        self.photo_description = None
        self.photo = None
        self.visual_context = None
        self.pending_visual_action = None
        self.save()
        return event

    ## The slot LLM
    def get_focus(self):
        return f"The activity to fill in is: {self.action['label']} ({self.action['text']})"



    def get_conversation(self):
        # Get the conversation turns
        turns = "\n".join(
            f"{speaker}: {text}"
            for speaker, _, text in self.turns
        )

        # Get previously recorded activities
        previous_activities = []

        for event in self.day.values():
            previous_activities.append({
                "activity": event.get("event_label"),
                "when": event.get("when"),
                "how_long": event.get("how_long"),
                "where": event.get("where"),
                "with_whom": event.get("with_whom")
            })

        context = (
            "Previously recorded activities "
            "(may contain inferred values):\n"
            + json.dumps(previous_activities, ensure_ascii=False)
        )

        # Add visual observations from the uploaded image
        visual_context = ""

        if getattr(self, "visual_context", None):
            if isinstance(self.visual_context, (dict, list)):
                visual_description = json.dumps(
                    self.visual_context,
                    ensure_ascii=False,
                    indent=2
                )
            else:
                visual_description = str(self.visual_context)

            visual_context = (
                "\n\nVisual observations from the uploaded image "
                "(these are observations, not yet confirmed by the user):\n"
                + visual_description
            )

        # Include the potential activity identified from the image
        pending_action = ""

        if getattr(self, "pending_visual_action", None):
            pending_action = (
                "\n\nPotential activity identified from the image:\n"
                + json.dumps(
                    self.pending_visual_action,
                    ensure_ascii=False,
                    indent=2
                )
            )

        # Combine all available context
        return (
            f"{context}\n\n"
            f"{turns}"
            f"{visual_context}"
            f"{pending_action}\n\n"
            f"{self.get_focus()}"
        )

    

    """
    def get_conversation(self):
        turns = "\n".join(
            f"{speaker}: {text}"
            for speaker, _, text in self.turns
        )

        previous_activities = []

        for event in self.day.values():
            previous_activities.append({
                "activity": event.get("event_label"),
                "when": event.get("when"),
                "how_long": event.get("how_long"),
                "where": event.get("where"),
                "with_whom": event.get("with_whom")
            })

        context = (
            "Previously recorded activities "
            "(may contain inferred values):\n"
            + json.dumps(previous_activities, ensure_ascii=False)
        )

        return f"{context}\n\n{turns}\n\n{self.get_focus()}"

    """
    
    # def get_conversation(self):
    #     turns = "\n".join(f"{speaker}: {text}" for speaker, _, text in self.turns)
    #     return f"{turns}\n\n{self.get_focus()}"

    # def extract_actions(self):
    #     """Asks the slot LLM for the separate actions in the answer about a part of the day, in temporal order."""
    #     noted = ""
    #     if self.part_labels:
    #         noted = f"\nThese were already noted, do not list them again: {', '.join(self.part_labels)}."
    #     instruction = f"""
    #         You list the actions in the {self.part_name} of {self.name} from what {self.name} said in an interview.
    #         Return a JSON object with a list of actions, one for each separate thing {self.name} did, in the order in
    #         which they happened. If the user does not say when, put them in the order that makes sense,
    #         e.g. waking up before breakfast. Each action has:
    #         - label: a short label, e.g. "breakfast" or "cycling to work"
    #         - text: what the user said about this action, copied from the answer, only the part about this action
    #         Only use what the user said. Return an empty list if the user did not do anything or has nothing to tell.{noted}
    #         """
    #     try:
    #         response = self.client.chat.completions.create(
    #             model=self.model, temperature=0,
    #             messages=[{"role": "system", "content": instruction},
    #                       {"role": "user", "content": f"Agent: {self.part_question}\nUser: {self.part_answer}\n\nJSON:"}],
    #             response_format={"type": "json_schema", "json_schema": {"name": "actions", "schema": ACTIONS_SCHEMA}})
    #         actions = parse_json(response.choices[0].message.content).get("actions", [])
    #     except Exception as e:
    #         print("Could not list the actions:", e)
    #         return []
    #     return [{"label": str(action.get("label") or "").strip() or "activity",
    #              "text": str(action.get("text") or "").strip() or self.part_answer}
    #             for action in actions if isinstance(action, dict)]

    def extract_actions(self):
        """Extracts all distinct activities from the user's answer,
        in chronological order."""

        noted = ""
        if self.part_labels:
            noted = f"""
            Activities already recorded in this part of the day:
            {json.dumps(self.part_labels)}

            Do not extract these activities again unless the user
            describes a genuinely separate occurrence.
            Corrections or additional details about an existing
            activity are not new activities.
            """

        instruction = f"""
        You are an activity extraction component in a conversational
        agent that reconstructs someone's daily activities.

        Your task is to identify ALL distinct activities mentioned by
        {self.name} in their answer about the {self.part_name}.

        IMPORTANT: One user answer can contain MANY activities.
        You must extract every distinct activity, not just the first
        or most important one.

        Interpret short answers in relation to the
        preceding interviewer question.

        For example:
        Agent: "What time did you wake up?"
        User: "At 8."

        Extract waking up as an activity with
        the provided time.

        Distinguish travelling to work or university from
        working or studying at the destination.

        Do not assume that mentioning a commute means
        the user has already described their work or studies.

        RULES:

        1. Extract every distinct activity explicitly mentioned.
        2. Maintain the chronological order in which the activities
        happened.
        3. If the user mentions multiple activities in one sentence,
        separate them into individual activities where appropriate.
        4. Do not combine independent activities into one event.
        5. Do not unnecessarily split one coherent activity into
        several smaller actions.
        6. Preserve the information provided by the user.
           Never invent activities or additional details.
        . Each activity must have:
            - label: A short, descriptive name.
            - text: The specific part of the user's answer describing
                that activity.
            - category: The most appropriate activity category.
        8. Do not create duplicate activities from corrections
           or repeated mentions.
        9. Return an empty list if no new activities are mentioned.
        10. Set finished to true only when the user clearly
            indicates that they have nothing else to report
            about the current part of the day.

            If the user is thinking, hesitating or confirms
            that they did something else without describing it,
            set finished to false.

        ACTIVITY CATEGORIES:

        - waking_up: waking up or getting out of bed.
        - sleeping: going to sleep, sleeping or taking a nap.
        - personal_care: showering, brushing teeth, getting dressed.
        - food_and_drink: eating, drinking or preparing meals.
        - transport: walking, cycling, driving or travelling somewhere.
        - work_and_education: working, studying, lectures or meetings.
        - social: visiting friends, calling family or socialising.
        - leisure_and_sports: exercising, gaming, reading or watching TV.
        - daily_tasks: shopping, cleaning or household tasks.
        - other: activities that do not fit the categories above.

        Assign exactly one category to each activity.
        Classify based on the purpose of the activity.
        For example, cycling to university is transport,
        while cycling for exercise is leisure_and_sports.

        EXAMPLE 1:

        User:
        "I woke up at 7, had breakfast with my girlfriend,
        cycled to university and attended a lecture."

        Output:
        {{
            "finished": false,
            "actions": [
                {{
                    "label": "waking up",
                    "text": "I woke up at 7",
                    "category": "waking_up"
                }},
                {{
                    "label": "breakfast",
                    "text": "had breakfast with my girlfriend",
                    "category": "food_and_drink"
                }},
                {{
                    "label": "cycling to university",
                    "text": "cycled to university",
                    "category": "transport"
                }},
                {{
                    "label": "attending a lecture",
                    "text": "attended a lecture",
                    "category": "work_and_education"
                }}
            ]
        }}

        EXAMPLE 2:

        User:
        "I went to the supermarket, bought groceries,
        came home and cooked dinner."

        Output:
        {{
            "finished": false,
            "actions": [
                {{
                    "label": "grocery shopping",
                    "text": "went to the supermarket and bought groceries",
                    "category": "daily_tasks"
                }},
                {{
                    "label": "cooking dinner",
                    "text": "came home and cooked dinner",
                    "category": "food_and_drink"
                }}
            ]
        }}

        EXAMPLE 3:

        User:
        "I had lunch with Sarah and then we went shopping.
        Afterwards, I watched television at home."

        Output:
        {{
            "finished": false,
            "actions": [
                {{
                    "label": "having lunch",
                    "text": "had lunch with Sarah",
                    "category": "food_and_drink"
                }},
                {{
                    "label": "shopping",
                    "text": "we went shopping",
                    "category": "daily_tasks"
                }},
                {{
                    "label": "watching television",
                    "text": "I watched television at home",
                    "category": "leisure_and_sports"
                }}
            ]
        }}

        {noted}

        Return ONLY the JSON object containing all extracted activities.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": instruction},
                    {
                        "role": "user",
                        "content": (
                            f"Agent: {self.part_question}\n"
                            f"User: {self.part_answer}\n\nJSON:"
                        )
                    }
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "actions",
                        "schema": ACTIONS_SCHEMA
                    }
                }
            )

            result = parse_json(
                response.choices[0].message.content
            )

            actions = result.get("actions", [])
            finished = result.get("finished") is True

        except Exception as e:
            print("Could not list the actions:", e)
            return [], False

        extracted = []

        for action in actions:
            if not isinstance(action, dict):
                continue

            label = str(action.get("label") or "").strip()
            text = str(action.get("text") or "").strip()
            category = action.get("category", "other")

            if category not in SLOT_PRIORITY:
                category = "other"

            if label and text:
                extracted.append({
                    "label": label,
                    "text": text,
                    "category": category
                })

        # Debugging: inspect what the model extracted
        print("\nExtracted activities:")
        for i, action in enumerate(extracted, 1):
            print(f"{i}. {action['label']}: {action['text']}")

        return extracted, finished

    def get_slot_statuses(self):
        """Assess which slots still require a question."""

        instruction = f"""
            Read what the user said about the activity at the end.
            Only assess that activity, not the other activities.

            Slots:
            - with_whom: who took part in the activity
            - what: the specific content, objects or topics involved.
              The activity label alone is not sufficient.
            - with_what: the tools, devices or vehicles that were used
            - where: the place where it happened
            - start_time: the clock time at which it started
            - how_long: how long it took

            Assign one status to each slot:
            - mentioned: the user explicitly provided the
              information, or said they do not know.

            - inferred: the actual value can be derived
              with sufficient evidence.

            - missing: the information is relevant but
              has not been provided or cannot be inferred.

            - irrelevant: the slot genuinely does not apply
              to this specific activity.

            {INFERENCE_RULES}

            Interpret short answers such as "yes" and "no" in
            relation to the preceding question.

            Location, start time and duration are important
            for every activity. Do not mark them as irrelevant.

            Ask for missing information unless it can be
            reasonably inferred from the conversation.

            Accept approximate start times and durations.

            If the user does not know, does not remember
            or does not want to answer, mark the slot as mentioned.

            Only mark a slot as irrelevant when it genuinely
            does not apply to the activity, not because its
            value is unknown.

            Only consider information belonging to the current
            activity. Do not treat suggestions from the interviewer
            or unconfirmed visual interpretations as confirmed facts.

            Do not assume the user was alone.
            For meals, education, work, transport, sports and
            leisure, ask with whom if this is unknown.

            For education and work, ask about specific subjects,
            tasks or topics if these are unknown.

            Never mark a slot as inferred unless an actual value
            can be determined from the available information.
            """

        schema = {
            "type": "object",
            "required": SLOT_ORDER,
            "properties": {
                slot: {
                    "type": "string",
                    "enum": [
                        "mentioned",
                        "inferred",
                        "missing",
                        "irrelevant"
                    ]
                }
                for slot in SLOT_ORDER
            }
        }

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content":
                    self.get_conversation() + "\n\nJSON:"}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "slot_statuses",
                    "schema": schema
                }
            }
        )

        self.slot_statuses = parse_json(
            response.choices[0].message.content
        )

        return self.slot_statuses
    # def get_mentioned_slots(self):
    #     """Asks the slot LLM which slots the user already answered about this action, so that the agent only asks for
    #     the others. A yes/no question per slot is more reliable than checking which slots the LLM leaves empty,
    #     since the LLM tends to guess the slots that were not mentioned."""
    #     instruction = """
    #         Read what the user said and tell for each question whether the user already answered it for the
    #         activity at the end. Only that activity counts, not the other activities in the answer.
    #         - with_whom: who took part in the activity, or that the user was alone
    #         - what: the specific content, objects or topics involved in
    #             the activity. The activity label alone is not sufficient.
    #             For example, "I had breakfast" is false, while
    #             "I had eggs for breakfast" is true.
    #         - with_what: the tools, devices or vehicles that were used
    #         - where: the place where it happened
    #         - start_time: the clock time at which it started
    #         - how_long: how long it took

    #         Do not confuse activity labels with slot values.
    #         Only consider information confirmed by the user
    #         for the current activity.
    #         Answer true only if the user explicitly answered the slot,
    #         including when the answer is nobody or nothing.

    #         Also answer true if the user explicitly says they do not
    #         know, do not remember or do not want to answer that slot.

    #         Answer false if the slot has not been addressed or if
    #         you would have to guess.
    #         """
    #     schema = {"type": "object", "required": SLOT_ORDER,
    #             "properties": {slot: {"type": "boolean"} for slot in SLOT_ORDER}}
    #     response = self.client.chat.completions.create(
    #         model=self.model, temperature=0,
    #         messages=[{"role": "system", "content": instruction},
    #                 {"role": "user", "content": self.get_conversation() + "\n\nJSON:"}],
    #         response_format={"type": "json_schema", "json_schema": {"name": "mentioned", "schema": schema}})
    #     return parse_json(response.choices[0].message.content)

    def get_example_where(self):
        # the home of the user as the end of the example for where, e.g. ["Leiden", "the Netherlands", "Europe"]
        home = [part.strip() for part in self.home.split(",") if part.strip()] + ["Europe"]
        return json.dumps([f"kitchen of {self.pronoun} house", "kitchen", f"{self.pronoun} house"] + home)

    def get_slot_prompt(self):
        instruction = f"""
            You fill the slots of one activity in the day of {self.name} from an interview with {self.name}.
            The answer can contain more activities: only fill the slots of the activity at the end.
            {self.name} lives in {self.home}. Write about {self.name} in the third person, using "{self.pronoun}"
            as possessive pronoun, e.g. "bedroom of {self.pronoun} house".

            Return a JSON object with the slots:
            - event_type: one of {", ".join(self.event_types)}
            - event_label: a short label for the activity, e.g. "breakfast" or "cycling to work"
            - description: one short sentence about the activity without the subject, e.g. "made coffee and read the news"
            - what: the things the activity was about: food, objects, topics, e.g. ["coffee", "newspaper"]
                Do not use the activity label itself or generic descriptions as slot values.
                For example, "I had breakfast" returns [], while "I had eggs for breakfast" returns ["eggs"].
            - with_what: the tools, devices or vehicles that were used, e.g. ["coffee machine", "bicycle"]
            - with_whom: the people or animals that took part, with their relation if known, e.g. ["his colleague Tom"]
            - where: the place from the most specific to the most general, ending with the town, country and continent,
                e.g. {self.get_example_where()}
            - start_time: the time at which the activity started as "HH:MM" in 24 hours
            - how_long: the duration in minutes

            {INFERENCE_RULES}

            Interpret short answers such as "yes" and "no" in
            relation to the preceding question.

            Use an empty list if no value is known or can reasonably
            be inferred, or if the user said there was nothing or nobody.

            For example, ["alone"] or ["herself"] is wrong, [] is right.

            Respect explicit unknown or declined answers.
            Use null for start_time and how_long when they cannot
            be determined.

            Only assign values to the current activity.
            Use information from other activities when it supports
            a reasonable inference about the current activity.

            - Ask about the specific day being described,
            not the user's general habits or routines.

            Examples:
            - "I woke up": with_whom ask false, what ask false, with_what ask false default ["bed", "alarm clock"],
            where ask false default ["bedroom"], start_time ask true, how_long ask false.
            - "I took a shower": with_whom ask false, what ask false, with_what ask false default ["shower"],
            where ask false default ["bathroom"], start_time ask true, how_long ask false.
            - "I made pasta": what mentioned, with_what ask false default ["pot", "stove"], with_whom ask false,
            where ask false default ["kitchen"], start_time ask true, how_long ask true.
            - "I had a meeting": with_whom ask true, what ask true, with_what ask false, where ask true,
            start_time ask true, how_long ask true.
            - "I cycled to work": with_whom ask false, what ask false, with_what mentioned or default ["bicycle"],
            where ask false, start_time ask true, how_long ask true.
            """
        instruction += "\nExamples of events from other people:\n\n" + "\n\n".join(self.examples)
        return [{"role": "system", "content": instruction},
                {"role": "user", "content": f"The agent asked about the {self.part_name}.\n\n{self.get_conversation()}\n\nJSON:"}]

    def fill_slots(self):
        response = self.client.chat.completions.create(
            model=self.model, messages=self.get_slot_prompt(), temperature=0,
            response_format={"type": "json_schema", "json_schema": {"name": "event", "schema": self.schema}})
        return parse_json(response.choices[0].message.content)

    def has_photo(self):
        """Whether the user has a photo of the action: the slot LLM checks it if the user used a word such as photo, so
        that e.g. 'we looked at photos of the baby' is not taken for a photo of the action. Only what the user said
        about this action counts, not the rest of the answer about the part of the day."""
        utterances = [self.action["text"]] + [text for speaker, _, text in self.turns[2:] if speaker == "User"]
        if not any(PHOTO_WORDS.search(text) for text in utterances):
            return False
        instruction = """
            Read what the user said about an activity, the activity at the end. Does the user say that they have, took
            or show a photo of that activity, e.g. "Here's a photo of us" or "Someone took a picture of me"? Answer false
            if photos are only part of the activity, e.g. "we looked at photos" or "I printed photos", or if the photo
            belongs to another activity in the answer.
            """
        schema = {"type": "object", "required": ["has_photo"], "properties": {"has_photo": {"type": "boolean"}}}
        response = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": instruction},
                      {"role": "user", "content": self.get_conversation() + "\n\nJSON:"}],
            response_format={"type": "json_schema", "json_schema": {"name": "photo", "schema": schema}})
        return bool(parse_json(response.choices[0].message.content).get("has_photo"))

    def describe_photo(self):
        """Asks the slot LLM what can be seen on the photo according to the description of the user: a note about the
        photo, the roles that the photo shows (fills) with their values and the people on the photo."""
        instruction = f"""
            {self.name} has a photo of an activity and describes what is on it. Return a JSON object with:
            - note: one sentence about the photo, in the third person, e.g. "Photo {self.pronoun} colleague took at
              the canteen table during lunch; shows three nurses with trays of soup"
            - fills: the roles that can be seen on the photo, from: what (the food, objects or topics), with_what (the
              tools, devices or vehicles), with_whom (the people or animals with {self.name}), where (the place)
            - what, with_what, with_whom, where: the values of these roles that can be seen on the photo, e.g.
              {{"what": ["tomato soup"], "with_what": ["spoon"], "with_whom": ["{self.pronoun} colleague Ingrid"],
              "where": ["hospital canteen"]}}, an empty list for a role that cannot be seen
            - people_in_photo: the people on the photo, also {self.name}, with their name, e.g. "{self.name}", their
              role, e.g. "the narrator" for {self.name} or "colleague", their position on the photo, e.g. "left", and
              their appearance, e.g. "woman with short grey hair", an empty string for what the user did not say
            Only use what the user said about the photo of the activity at the end, do not make things up.
            """
        people = {"type": "array", "items": {"type": "object", "required": ["name", "role", "position", "appearance"],
                                             "properties": {key: {"type": "string"} for key in
                                                            ["name", "role", "position", "appearance"]}}}
        schema = {"type": "object", "required": ["note", "fills", *PHOTO_ROLES, "people_in_photo"],
                  "properties": {"note": {"type": "string"},
                                 "fills": {"type": "array", "items": {"type": "string", "enum": PHOTO_ROLES}},
                                 **{role: {"type": "array", "items": {"type": "string"}} for role in PHOTO_ROLES},
                                 "people_in_photo": people}}
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": self.get_conversation() + "\n\nJSON:"}],
                response_format={"type": "json_schema", "json_schema": {"name": "photo", "schema": schema}})
            photo = parse_json(response.choices[0].message.content)
        except Exception as e:
            print("Could not describe the photo:", e)
            photo = {}
        photo["fills"] = [role for role in PHOTO_ROLES if role in photo.get("fills", [])]
        return photo

    ## Making the events
    def make_photo(self, lists):
        """The photo of the event as in the example days: the roles that the photo shows (fills) and their values
        (gold). The values are taken from the slots, which the LLM filled with the whole conversation, e.g. with a
        where that ends with the town, country and continent, or else from the description of the photo."""
        gold = {}
        for role in self.photo["fills"]:
            values = lists[role] or [str(value) for value in self.photo.get(role) or []]
            if role == "with_whom":
                values = [person for person in values if person.lower() not in NOT_OTHERS | {self.name.lower()}]
            if values:
                gold[role] = values
        photo = {"file": None, "note": self.photo.get("note") or self.photo_description, "fills": list(gold),
                 "gold": gold}
        if self.photo.get("people_in_photo"):
            photo["people_in_photo"] = self.photo["people_in_photo"]
        return photo

    def make_event(self, slots):
        """An event with the slots in the order of the example days. A start time or duration that the user did not
        give is left out: when then only has the part of the day and how_long is null."""
        start_time = slots.get("start_time")
        if not start_time or not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", start_time):
            start_time = None
        how_long = slots.get("how_long")
        if not isinstance(how_long, int) or how_long <= 0:
            how_long = None
        lists = {slot: [str(value) for value in (slots.get(slot) or [])] for slot in LIST_SLOTS}
        # the LLM sometimes puts the narrator in with_whom when the user was alone
        not_others = NOT_OTHERS | {self.name.lower()}
        lists["with_whom"] = [person for person in lists["with_whom"] if person.lower() not in not_others]
        event_type = slots.get("event_type")
        event = {"event_type": event_type if event_type in self.event_types else "special",
                 "event_label": slots.get("event_label") or self.action["label"],
                 "who": [self.name],
                 "what": lists["what"],
                 "description": slots.get("description") or "",
                 # the questions of the agent about this event and the answers of the user with the number of the
                 # turn in the conversation: human_turn[i] is the answer to agent_turn[i], with the next turn_id,
                 # and has an empty utterance if the question was skipped
                 "agent_turn": [make_turn(turn_id, text) for speaker, turn_id, text in self.turns if speaker == "Agent"],
                 "human_turn": [make_turn(turn_id, text) for speaker, turn_id, text in self.turns if speaker == "User"],
                 "where": lists["where"],
                 "when": make_when(start_time) if start_time else [self.part_name],
                 "how_long": how_long,
                 "with_what": lists["with_what"],
                 "with_whom": lists["with_whom"]}
        if self.photo:
            # the roles on the photo have the placeholder, their values are in the gold of the photo
            event["photo"] = self.make_photo(lists)
            for role in event["photo"]["fills"]:
                event[role] = PHOTO_PLACEHOLDER
        return event

    ## Coreference chains
    def get_coreference_chains(self):
        """The narrator and the people in with_whom as entities with their mentions in the events.
        The LLM groups the mentions that refer to the same entity, e.g. 'his wife Gerda' and 'Gerda'."""
        narrator_id = slug(self.name)
        chains = [{"entity_id": narrator_id, "name": self.name, "type": "person", "description": "the narrator",
                   "mentions": [{"event": key, "field": "who", "mention": self.name} for key in self.day]}]
        mentions = list(dict.fromkeys(mention for event in self.day.values()
                                      for mention in get_role_values(event, "with_whom")))
        if not mentions:
            return chains

        entities = self.group_mentions(mentions)
        # mentions the LLM did not assign get an entity of their own
        assigned = {mention for entity in entities for mention in entity["mentions"]}
        entities += [{"name": mention, "type": "person", "description": "", "mentions": [mention]}
                     for mention in mentions if mention not in assigned]
        entity_ids = {narrator_id}
        for entity in entities:
            entity_id = slug(entity["name"])
            while entity_id in entity_ids:
                entity_id += "_2"
            entity_ids.add(entity_id)
            chains.append({"entity_id": entity_id, "name": entity["name"], "type": entity["type"],
                           "description": entity["description"],
                           # a mention on a photo has the field photo.gold.with_whom, as in the example days
                           "mentions": [{"event": key, "field": get_with_whom_field(event), "mention": mention}
                                        for key, event in self.day.items()
                                        for mention in get_role_values(event, "with_whom")
                                        if mention in entity["mentions"]]})
        return chains

    def group_mentions(self, mentions):
        instruction = f"""
            These are mentions of people, groups or animals in the day of {self.name}.
            Group the mentions that refer to the same entity. Return a JSON object with a list of entities, each with
            a short name, a type (person, group or animal), a short description of the relation to {self.name},
            e.g. "{self.name}'s colleague", and the mentions exactly as given. Every mention belongs to one entity.
            """
        schema = {"type": "object", "required": ["entities"], "properties": {"entities": {"type": "array", "items": {
            "type": "object", "required": ["name", "type", "description", "mentions"],
            "properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["person", "group", "animal"]},
                           "description": {"type": "string"},
                           "mentions": {"type": "array", "items": {"type": "string", "enum": mentions}}}}}}}
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": "Mentions:\n" + "\n".join(mentions)}],
                response_format={"type": "json_schema", "json_schema": {"name": "entities", "schema": schema}})
            entities = parse_json(response.choices[0].message.content).get("entities", [])
        except Exception as e:
            print("Could not group the mentions:", e)
            return []
        # a mention can only belong to one entity
        seen = set()
        for entity in entities:
            entity["mentions"] = [mention for mention in entity["mentions"] if mention not in seen]
            seen.update(entity["mentions"])
        return [entity for entity in entities if entity["mentions"]]

    ## Saving
    def save(self, with_chains=False):
        if not self.day:
            return
        if not self.path:
            os.makedirs(self.output_folder, exist_ok=True)
            file_name = f"day_{slug(self.name)[:40]}_part_actions_{datetime.now():%Y%m%d_%H%M}.json"
            self.path = os.path.join(self.output_folder, file_name)
        day = dict(self.day)
        if with_chains:
            try:
                day["coreference_chains"] = self.get_coreference_chains()
            except Exception as e:
                # the events are always saved, also when the chains cannot be made
                print("Could not make the coreference chains:", e)
        with open(self.path, "w") as json_file:
            json.dump(day, json_file, indent=2, ensure_ascii=False)

    def finish(self):
        # an action of which the user answered only some of the follow-up questions is also kept
        if self.state in ("slot", "photo") and self.turns:
            self.add_event()
        # so are the actions the user described but the agent did not get to
        while self.actions:
            self.action = self.actions.pop(0)
            self.turns = [("Agent", self.part_question_id, self.part_question), ("User", self.part_turn_id, self.part_answer)]
            self.add_event()
        self.state = "done"
        if not self.day:
            return Act(f"Thank {self.name or 'the user'} and say goodbye. Say that nothing was told about the day, so "
                       f"there is nothing to save.", "Thank you! You did not tell me about any events, so there is nothing to save.",
                       question=False)
        self.save(with_chains=True)
        events = f"{len(self.day)} event{'s' if len(self.day) > 1 else ''}"
        return Act(f"Thank {self.name} warmly for telling you about their day and say goodbye. Do not ask anything.",
                   f"Thank you for telling me about your day!", question=False,
                   suffix=f"I saved {events} to {self.get_display_path()}")

    def get_display_path(self):
        """The path of the saved day relative to the root of the project, which is easier to find."""
        path = os.path.abspath(self.path)
        return os.path.relpath(path, PROJECT_ROOT) if path.startswith(PROJECT_ROOT + os.sep) else path


def get_model(client, url):
    try:
        return client.models.list().data[0].id
    except Exception as e:
        raise SystemExit(f"Could not reach the llama.cpp server at {url}, is it running? ({e})")


def main():
    parser = argparse.ArgumentParser(description="Scripted agent that asks a user about their day, part by part")
    parser.add_argument("--url", default=SLOT_URL, help="URL of the llama.cpp server of the slot LLM")
    parser.add_argument("--writer-url", default=WRITER_URL, help="URL of the llama.cpp server of the writer LLM (Ministral)")
    parser.add_argument("--plain", action="store_true", help="Do not use the writer LLM, only the scripted questions")
    parser.add_argument("--examples", default=EXAMPLE_DAYS, help="Folder with the example days")
    parser.add_argument("--output", default=OUTPUT_FOLDER, help="Folder in which the day is saved")
    parser.add_argument("--ask-all", action="store_true", help="Ask every slot, also when it was already mentioned")
    args = parser.parse_args()

    client = OpenAI(base_url=args.url, api_key="sk-no-key-required")
    model = get_model(client, args.url)
    print("Slot model served by llama.cpp:", model)

    writer = None
    if not args.plain:
        writer_client = OpenAI(base_url=args.writer_url, api_key="sk-no-key-required")
        writer_model = get_model(writer_client, args.writer_url)
        print("Writer model served by llama.cpp:", writer_model)
        writer = ResponseWriter(writer_client, writer_model)

    agent = Actioninterviewer(client, model, writer, args.examples, args.output, args.ask_all)
    print("Agent:", agent.start())
    while not agent.done:
        try:
            utterance = input("You: ")
        except (EOFError, KeyboardInterrupt):
            utterance = "stop"
        print("Agent:", agent.respond(utterance))


if __name__ == "__main__":
    main()
