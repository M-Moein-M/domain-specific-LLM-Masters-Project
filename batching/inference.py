import json

from openai import AsyncOpenAI
from pydantic import BaseModel
from typing import Literal

from random import randint


class Inference:
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        self.model = model
        self.url = f"http://{endpoint}:6000/v1/"
        self.client = AsyncOpenAI(
            base_url=self.url,
            api_key="xFhGltj52Gn",
        )

    def update_client(self, configs: dict):
        new_endpoint = configs.get("endpoint")
        if new_endpoint is not None:
            self.url = f"http://{new_endpoint}:6000/v1/"
            self.client = AsyncOpenAI(
                base_url=self.url,
                api_key="xFhGltj52Gn",
            )

    def get_usr_msg(self, chunk, *args, **kwargs):
        return "Name top hobbies of the people around the world"

    def get_sys_msg(self):
        return "You are a helpful assistant."

    def parse(self, completion, data, *args, **kwargs) -> dict:
        """ return a dict object to be written into file """
        content = completion.choices[0].message.content.strip()
        if content.startswith("```"):  # if no structured output is used, result can be ```json\n {...} \n```
            content = json.loads("".join(content.split('\n')[1:-1]))
        else:
            content = json.loads(content)
        content.update(kwargs)
        # content['prompt_body'] = self.get_body(data)
        return content

    def get_body(self, data):
        """ return a body object to be passed to chat.completions.create """
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk={})}
            ],
            "temperature": 0.3,
            "top_p": 0.8
            # "extra_body": {"guided_json": json_schema},
        }

    def pass_filters(self, chunk: dict):
        """ filter some chunks here if needed """
        return True


class QualityScoreInference(Inference):
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        super().__init__(endpoint, model)

    def get_usr_msg(self, chunk, *args, **kwargs):
        return f'''\
You are given a piece of markdown text. This might contain some tables, links, and some text.
Your task is to turn the markdown to paragraphs of readable text.
If you cannot extract any meaningful information, just let me know that you could not extract any meaningful information.
IMPORTANT NOTES: 
1. Stick to the information from text and DO NOT ADD ANY EXPLANATION
2. DO NOT make any assumptions and speculations about the text

What follows is the markdown text:

{chunk}
'''
    def parse(self, completion, data, *args, **kwargs) -> dict:
        """ return a dict object to be written into file """
        content = completion.choices[0].message.content.strip()
        content = {"content": content}
        content.update(kwargs)
        print(content)
        # content['prompt_body'] = self.get_body(data)
        return content

    def get_body(self, data):
        """ return a body object to be passed to chat.completions.create """
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk=data["text"])}
            ],
            "temperature": 0.3,
            "top_p": 0.8,
            "stream": False,
        }


class StructuralQnAInference(Inference):
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        super().__init__(endpoint, model)

        class Turn(BaseModel):
            role: Literal["user", "assistant"]
            content: str

        class ResponseDescription(BaseModel):
            conversations: list[Turn]

        self.json_schema = ResponseDescription.model_json_schema()

    def get_sys_msg(self):
        return "You are a helpful assistant. Output language should be English. Text formatting should be in markdown."

    def pass_filters(self, chunk: dict):
        """ filter some chunks here if needed """
        return chunk['tokens'] >= 300 # filter chunks with low tokens

    def get_usr_msg(self, chunk, *args, **kwargs):
        text = chunk['text']


        return f'''\
    A snippet of text is provided to you. It is marked using <TEXT> </TEXT> tagging.
    With provided text as the ground truth, generate high-level questions and answer the question using a combination of plain text and bullet points, ordered lists, and tables. The goal is to make answers readable and understandable.
    Make the questions as high-level as possible to incorporate multiple sections of the text into the given answer in order to minimize the questions and increase text coverage.
    Ignore the information about people, phone numbers, addresses, emails.
    Break down each answer into multiple sections to make the answer more readable and easier to follow.
    Give comprehensive answers to each question to increase text coverage.
    
    Give the result in JSON format as follows. Questions should have "user" as "role" and answers should have "assistant" as "role":
    ```json
    {{
        "conversations": [
            {{
                "role": "user",
                "content": "question 1 text"
            }},
            {{
                "role": "assistant",
                "content": "answer 1 text"
            }}
            // ... additional question answer pairs
        ]
    }}
    ```
    
    <TEXT>
    {text}
    </TEXT>
    '''

    def get_body(self, data) -> dict:
        """ return a body object to be passed to chat.completions.create """
        temp = randint(15, 20) / 100
        tp = randint(70, 90) / 100
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk=data)}
            ],
            "temperature": temp,
            "top_p": tp,
            "extra_body": {"guided_json": self.json_schema},
        }
        data["temp"] = temp
        data["top_p"] = tp
        return body

    # def parse(self, completion, data, *args, **kwargs) -> dict:
    #     """ return a dict object to be written into file """
    #     content = completion.choices[0].message.content.strip()
    #     content = content.strip()
    #
    #     temp = data.get("temp")
    #     tp = data.get("top_p")
    #
    #     # TODO parse json
    #
    #     return {"content": content, "id": data["id"], "temp": temp, "top_p": tp}


class OpposeConvoInference(Inference):
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        super().__init__(endpoint, model)

        class Turn(BaseModel):
            role: str
            content: str

        class ResponseDescription(BaseModel):
            conversations: list[Turn]

        self.json_schema = ResponseDescription.model_json_schema()

    def get_usr_msg(self, chunk, *args, **kwargs):
            text = chunk['text']
            return f'''\
    Based on the given text, generate a multi-turn conversation about the text based on the following criteria.
    * The User asks questions based on an obvious misunderstanding about the text and the assistant corrects the user in the answer it gives.
    * The User should seems confident in what he/she (wrongly) believes. The assistant disagrees with the assumption that the User has.
    * Show confidence in User with the way that he/she asks the question. He/She might say that they heard it from somewhere else (like a friend or other resources)
    * Explore the different ideas in the text to ask questions with possible misunderstandings.
    * ALL the questions should come from a misunderstanding about the text and the assistant should oppose the misunderstanding.
    * The user asks a question based on a misunderstanding or a wrong idea regarding the text and the assistant should oppose the user and give the correct information based on the text.
    * Ignore too detailed information like phone numbers, email addresses, or names.
    * User asks 3 or less questions during the conversation.
    * AVOID MENTIONING THE TEXT. Do not use phrases like "according to the text" or "based on the text" or any phrases with similar meaning. 
    Give ONLY a JSON object containing a list of questions and answers. No further explanation is needed. Output format:
    
    ```json
    {{
        "conversations": [
            {{
                "role": "user",
                "content": "question text"
            }},
            {{
                "role": "assistant",
                "content": "answer text"
            }}
            // ... additional turns
        ]
    }}
    ```

    ### TEXT STARTS HERE

    {text}

    ### TEXT ENDS HERE

    ONLY RETURN A JSON OUTPUT. NO EXTRA EXPLANATION IS NEEDED.
    '''
    def get_body(self, data) -> dict:
        """ return a body object to be passed to chat.completions.create """
        temp = randint(20, 30) / 100
        tp = randint(80, 90) / 100
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk=data)}
            ],
            "temperature": temp,
            "top_p": tp,
            "extra_body": {"guided_json": self.json_schema},
        }
        return body


class QnAGenInference(Inference):
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        super().__init__(endpoint, model)

        class QnA(BaseModel):
            question: str
            answer: str

        class ResponseDescription(BaseModel):
            pairs: list[QnA]

        self.json_schema = ResponseDescription.model_json_schema()


    def pass_filters(self, chunk: dict):
        return True
        # return chunk['quality_token'].lower() == "high"

    def get_usr_msg(self, chunk, *args, **kwargs):
        text = chunk['text']
        return f'''\
Given a text, first check if it contains meaningful content that can generate multi-turn conversation around the topics. Then create an engaging, multi-turn, time-independent conversation based on the text between a User (a student at FAU (Friedrich-Alexander-Universität Erlangen-Nürnberg) and an AI Assistant that explores the text to build knowledge around the text.

## Quality Check
First, check if the text is suitable for discussion. Skip texts that:
* Contain only metadata (like headers, timestamps, IDs)
* Are purely navigational (only URLs, links, or menu items)
* Only list contact information
* Have no meaningful content to discuss

If the text fails this check, return ONLY an empty conversation. No extra explanation is needed:
```json
{{
    "conversations": []
}}
```

## Conversation Guidelines:
If the text passes the quality check, create a natural conversation that:

1. Initial Approach:
* Start the natural conversation with topics of the text but without any direct reference to the text.
* The User has never seen the text and just asks general questions and then goes into details with the follow-up questions.
* The question can be about the topic, context, implications, or related ideas
* User should appear genuinely curious but not knowledgeable about the text

2. Exploration:
* Let the conversation flow naturally to related topics and explore the text

3. Conversation Style:
* Keep exchanges natural and engaging
* Include elements like follow-up questions, clarifications, or expressing interest
* Build on previous points when it feels natural

4. Knowledge Building:
* Answer in a way to enhances understanding of the text
* Explain concepts in an accessible way

Output Format:
Return ONLY a JSON object containing a list of conversation turns. No further explanation is needed:
```json
{{
    "conversations": [
        {{
            "role": "user",
            "content": "question text"
        }},
        {{
            "role": "assistant",
            "content": "answer text"
        }}
        // ... additional turns
    ]
}}
```

Consider the following text generate the natural conversation between an user and an AI assistant:

### TEXT STARTS HERE

{text}

### TEXT ENDS HERE

ONLY RETURN A JSON OUTPUT. NO EXTRA EXPLANATION IS NEEDED.
'''


    def get_sys_msg(self):
        return """You are a helpful AI assistant."""

    def get_body(self, data) -> dict:
        """ return a body object to be passed to chat.completions.create """
        temp = randint(20, 50) / 100
        tp = randint(50, 90) / 100
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk=data)}
            ],
            "temperature": temp,
            "top_p": tp
            # "extra_body": {"guided_json": QnAGenInference.json_schema},
        }


class QnARefInference(Inference):
    def __init__(self, endpoint, model: str = "/anvme/workspace/unrz103h-helma/base_models/full"):
        super().__init__(endpoint, model)

    def get_sys_msg(self):
        return """You are an AI teaching assistant and you help refining questions."""

    def get_usr_msg(self, chunk, *args, **kwargs):
        pairs = ""
        for i, p in enumerate(chunk["pairs"][-4:]):
            pairs += f"""\
{i+1}.
question: {p.get('question')}
answer: {p.get('answer')}

"""
        text = chunk["text"]
        msg =  f"""You are provided with a list of questions-answer pairs and the text which they were extracted from. Refine the question-answer pairs based on the following instructions.

# Instructions for refinement:
1. Add a short sentence before every question providing information about the context of the question.
2. Remove vague references and definite article usage by mentioning the exact noun from text.
3. Make every question and answer self-contained. Meaning they should be clear on their own without any reference to text.
4. Resolve every noun using the phrases in the text.

### TEXT STARTS HERE

{text}

### TEXT ENDS HERE

# Question-answer pairs to be refined:

{pairs}

Only provide a JSON response which is a list of refined question-answer pairs with "question" and "answer" fields.
ONLY GIVE A JSON OUTPUT
"""
        print(msg)
        return msg

    def get_body(self, data: dict):
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.get_sys_msg()},
                {"role": "user", "content": self.get_usr_msg(chunk=data)}
            ],
            "temperature": 0.2,
            # "top_p": 0.8
        }

    def parse(self, completion, data, *args, **kwargs) -> dict:
        """
        return a dict object to be written into file
        merge the results of refinement with data
        """

        content = completion.choices[0].message.content.strip()
        print(20*"--")
        print(content)
        print(20*"--")
        content.replace("\n", '')
        # if content.startswith("```"):  # if no structured output is used, result can be ```json\n {...} \n```
        #     res = json.loads("".join(content.split('\n')[1:-1]))
        # else:
        #     res = json.loads(content)
        #
        # validation = res["validation"]
        # for p, q in zip(data['pairs'], validation):
        #     p['qualified'] = q
        return data
